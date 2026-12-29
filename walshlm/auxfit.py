"""Independent secondary draws for long context, generated training replies and the 64x arm."""
from pathlib import Path
import numpy as np
import torch,time
from transformers import AutoModelForCausalLM
from . import guarded,train,variants,adaptive,fit,selector_index
from .streamed import restore,save_activation,serialize,verify_state
from .queue import read,sha

def needed(cfg):
    if cfg['seed']==1729:return None
    kind=cfg['variant']
    if kind=='segmented':return 'long'
    if kind in ('short','long','continuations'):return kind
    if max(cfg['A'],cfg['B'])>32 and kind=='default':return 'extension'
    return None

def prefix(cfg):
    return Path('.local/auxdraws')/str(cfg['seed'])/cfg['key']/(needed(cfg)+'.npy')

def plan(cfg):
    if not needed(cfg):return cfg
    data=prefix(cfg)
    # Omit the release-seed variant. Bind the independent split and any corrected prefix.
    files=[f for f in cfg['dependencies'] if not f.startswith('.local/variants/')
           and not (f.startswith('.local/clean/') and Path(f).stem=='extension')]
    if cfg.get('filtered'):
        cfg=dict(cfg,filtered=guarded.files(cfg['key'],cfg['seed'],262144))
    for name in ('streamed','guarded'):
        dep='walshlm/'+name+'.py'
        if dep not in files:files.append(dep)
    return dict(cfg,job='auxfit',dependencies=files+[str(data),str(data.with_suffix('.json'))])

def records(cfg):
    p=prefix(cfg)
    meta=read(p.with_suffix('.json'))
    stats=meta['stats']
    if (stats['name']!=needed(cfg) or stats['key']!=cfg['key'] or stats['seed']!=cfg['seed']
        or sha(p)!=stats['sha256']):raise ValueError('independent split')
    v=np.load(p,allow_pickle=False)
    extra=[]
    j=0
    for r in meta['rows']:
        extra.append((r,v[j:j+r['tokens']]))
        j+=r['tokens']
    if j!=len(v):raise ValueError('malformed variant')
    budget=8192*max(cfg['A'],cfg['B'])
    if needed(cfg)=='extension':
        if cfg['prose'] or budget!=524288:raise ValueError('64x only')
        if cfg.get('filtered'):first=guarded.samples(dict(cfg,A=32,B=1))
        else:first=variants.calibration(cfg['key'],cfg['seed'],262144)
        return first+variants.take(extra,262144)
    data=variants.take(extra,budget)
    if cfg['variant']=='segmented':
        return [(r,a[i:i+1024]) for r,a in data for i in range(0,len(a),1024)]
    return data

@torch.no_grad()
def work(run):
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('device')
    cfg=run.cfg
    mode=cfg['mode']
    data=records(cfg)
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
        base.to_empty(device='meta')
        if i+1==restored:
            verify_state(run,i,student,teacher)
    return serialize(run,model,stop)

