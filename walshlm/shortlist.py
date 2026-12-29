"""One independently checksummed tile at a time. Store selector IDs, never candidate weights."""
import time,os
import torch,numpy as np
from safetensors import safe_open
from .screen import screen

@torch.inference_mode()
def work(run):
    cfg=run.cfg
    shard=cfg['groups']
    i=0
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1100')
    with safe_open(cfg['weights'],framework='pt',device='cpu') as src:
        names=sorted((n for n in src.keys() if n.endswith('_proj.weight')),key=lambda k:(int(k.split('.')[2]),k))
        for name in names:
            w=src.get_tensor(name)
            assert w.shape[1]%32==0 and w.dtype==torch.bfloat16
            shape=list(w.shape)
            x=w.float().reshape(-1,32)
            rms=float(np.float32(x.double().square().mean().sqrt().item())) or 1.
            for j in range(0,len(x),shard):
                key=f'{name}@{j}'
                if i<len(run.done):
                    if run.done[i]['name']!=key: raise RuntimeError('invalid prefix')
                else:
                    run.current=key
                    t0=time.perf_counter()
                    v=x[j:j+shard].cuda()
                    result=screen(v,rms,modes=cfg['modes'],l=cfg['left'],keep=cfg['keep'])
                    state={m:ids.to(torch.int16).cpu() for m,(ids,err) in result.items()}
                    sse={m:err[:,0].double().sum().item() for m,(ids,err) in result.items()}
                    run.commit(key,state,sse=sse,shape=shape,rms=rms,groups=len(v),
                               seconds=time.perf_counter()-t0,peak=torch.cuda.max_memory_allocated())
                    del v,state,result
                i+=1
    assert len(run.done)==i
    return dict(matrices=len(names),groups=sum(m['metrics']['groups'] for m in run.done))
