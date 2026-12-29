"""Same fit as adaptive with rate-local tile reads, offloaded BF16 layers and bounded restarts."""
from pathlib import Path
import math,os,time
import torch,numpy as np
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file,load_file
from . import train,variants,adaptive,fit,selector_index
from .queue import read,sha,atomic,syncdir
from .model import export

def save_activation(run,i,teacher,student):
    path=run.path/'latest.safetensors'
    tmp=path.with_suffix('.pending')
    save_file(dict(teacher=teacher.cpu(),student=student.cpu()),str(tmp))
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.replace(tmp,path)
    atomic(run.path/'latest.json',dict(id=run.path.name,layers=i,sha=sha(path)))

def restore(run,model,tokens,device):
    data=run.path/'latest.safetensors'
    info=run.path/'latest.json'
    if run.done and data.exists() and info.exists():
        m=read(info)
        if m['id']==run.path.name and 0<m['layers']<=len(run.done) and sha(data)==m['sha']:
            state=load_file(data,device='cpu')
            return m['layers'],state['teacher'].to(device),state['student'].to(device)
    model.model.embed_tokens.to(device)
    x=model.model.embed_tokens(tokens)
    model.model.embed_tokens.cpu()
    return 0,x,x

def serialize(run,model,stop):
    cfg=run.cfg
    if len(run.done)!=stop:raise ValueError('incomplete')
    if stop<len(model.model.layers):return dict(layers=stop)
    folder=Path('.local/fitted')/cfg['key']/run.path.name
    if not folder.exists():
        current=[None,None]
        def fetch(name,w):
            i=int(name.split('.')[2])
            if i!=current[0]:current[:]=[i,run.load(i)]
            return current[1][name].numpy().tobytes()
        meta=export(cfg['source'],folder,cfg['mode'],fetch,dict(run=run.path.name,config=cfg))
    else:
        meta=read(folder/'walshlm.json')
        if meta['provenance']['run']!=run.path.name or not all(sha(folder/f)==h for f,h in meta['sha256'].items()):
            raise ValueError('unexpected artifact')
    (run.path/'latest.safetensors').unlink(missing_ok=True)
    return dict(layers=stop,projection_bytes=meta['projection_bytes'],file_sha=meta['sha256']['packed.safetensors'])

@torch.no_grad()
def work(run):
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('device')
    cfg=run.cfg
    mode=cfg['mode']
    data=variants.samples(cfg)
    model=AutoModelForCausalLM.from_pretrained(cfg['source'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    if cfg['weighting'] in ('attention','shuffled'):
        weights=variants.attention_importance(model.to(device),data,cfg['weighting']=='shuffled',cfg['seed'],cfg['emphasis'])
        model.cpu()
    else:weights=train.input_weights(cfg,data)
    importance=torch.tensor(weights,device=device)
    x=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device=device,dtype=torch.long)
    sink=torch.tensor(np.concatenate([np.arange(len(a))<4 for _,a in data]),device=device)
    batch=train.batches([len(a) for _,a in data],device)
    counts=dict(input_tokens=len(x),assistant_tokens=int(sum(a[:,1].sum() for r,a in data)),
                supervised=int((weights>0).sum()),weight_mass=float(weights.sum(dtype='d')))
    if len(x)!=8192*max(cfg['A'],cfg['B']):raise ValueError('budget')
    search=selector_index.Reader(cfg['shortlist'],mode) if cfg.get('shortlist') else None
    if search is not None and (search.cfg['checkpoint']!=cfg['key'] or search.cfg['keep']<cfg['keep']):
        raise ValueError('selector origin')
    lookup=train.screened(search)
    layers=model.model.layers
    stop=cfg.get('layers',len(layers))
    if not 0<stop<=len(layers):raise ValueError('depth')
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    tab=fit.table(device)
    resume,teacher,student=restore(run,model,x,device)
    restored=len(run.done)
    if resume:verify_state(run,resume-1,student,teacher)
    print('restored',resume,'completed',len(run.done),'input',counts,flush=True)
    for i in range(resume,stop):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        run.current=f'layer-{i}'
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        base=layers[i].to(device)
        if i+1<len(layers):layers[i+1].input_layernorm.to(device)
        if i<len(run.done):
            teacher,student=train.replay(model,mode,i,teacher,student,batch,run.load(i))
        else:
            teacher,student,packed,logs=adaptive.layerfit(model,cfg,i,teacher,student,batch,importance,tab,search,lookup,sink)
            stats=dict(**counts,student_sha=train.tensor_digest(student),teacher_sha=train.tensor_digest(teacher),
                      details=logs,peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
            if (i+1)%cfg['snapshot_every']==0 and i+1<stop:save_activation(run,i+1,teacher,student)
            run.commit(run.current,packed,**stats)
        base.cpu()
        if i+1==restored:
            verify_state(run,i,student,teacher)
    return serialize(run,model,stop)

def verify_state(run,i,student,teacher):
    metrics=run.done[i]['metrics']
    if (train.tensor_digest(student)!=metrics['student_sha'] or train.tensor_digest(teacher)!=metrics['teacher_sha']):
        raise ValueError('replayed activation mismatch')

