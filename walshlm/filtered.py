"""Apply the same solver to re-screened chat rows, retaining compatibility with old run IDs."""
from pathlib import Path
import numpy as np
import torch,time
from transformers import AutoModelForCausalLM
from . import guarded,train,streamed,selector_index,fit,adaptive,variants
from .queue import read,sha

@torch.no_grad()
def work(run):
    device='cuda:0'
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1100'):raise ValueError('worker device')
    cfg=run.cfg
    if read(Path('results/extra-clean.json'))['matches']!=0:raise ValueError('screening incomplete')
    data=guarded.samples(cfg)
    model=AutoModelForCausalLM.from_pretrained(cfg['source'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    if cfg['weighting'] in ('attention','shuffled'):
        weights=variants.attention_importance(model.to(device),data,cfg['weighting']=='shuffled',cfg['seed'],cfg['emphasis'])
        model.cpu()
    else:weights=train.input_weights(cfg,data)
    x=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device=device,dtype=torch.long)
    importance=torch.tensor(weights,device=device)
    sink=torch.tensor(np.concatenate([np.arange(len(a))<4 for _,a in data]),device=device)
    batch=train.batches([len(a) for _,a in data],device)
    counts=dict(input_tokens=len(x),assistant_tokens=int(sum(a[:,1].sum() for r,a in data)),
                supervised=int((weights>0).sum()),weight_mass=float(weights.sum(dtype='d')))
    if len(x)!=8192*max(cfg['A'],cfg['B']):raise ValueError('token budget')
    search=selector_index.Reader(cfg['shortlist'],cfg['mode']) if cfg.get('shortlist') else None
    if search is not None and (search.cfg['checkpoint']!=cfg['key'] or search.cfg['keep']<cfg['keep']):
        raise ValueError('wrong selector index')
    lookup=train.screened(search)
    layers=model.model.layers
    stop=cfg.get('layers',len(layers))
    if not 0<stop<=len(layers):raise ValueError('depth')
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    tab=fit.table(device)
    begin,teacher,student=streamed.restore(run,model,x,device)
    if begin:streamed.verify_state(run,begin-1,student,teacher)
    print('restored',begin,'completed',len(run.done),'input',counts,flush=True)
    for i in range(begin,stop):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        run.current=f'layer-{i}'
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        layer=layers[i].to(device)
        if i+1<len(layers):layers[i+1].input_layernorm.to(device)
        if i<len(run.done):
            teacher,student=train.replay(model,cfg['mode'],i,teacher,student,batch,run.load(i))
            streamed.verify_state(run,i,student,teacher)
        else:
            teacher,student,packed,logs=adaptive.layerfit(model,cfg,i,teacher,student,batch,importance,tab,search,lookup,sink)
            stats=dict(**counts,student_sha=train.tensor_digest(student),teacher_sha=train.tensor_digest(teacher),
                      details=logs,peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
            if (i+1)%cfg['snapshot_every']==0 and i+1<stop:streamed.save_activation(run,i+1,teacher,student)
            run.commit(run.current,packed,**stats)
        # Discard processed layers without copying them back. Export reads the pinned source again.
        layer.to_empty(device='meta')
    return streamed.serialize(run,model,stop)

