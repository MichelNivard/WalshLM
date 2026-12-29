"""Inspect weight tails and saturation, including groups missed by uniform row sampling."""
from pathlib import Path
import math,sys
import torch,numpy as np
from safetensors import safe_open
from walshlm import codec
from walshlm.queue import atomic,read,sha

def measure(w):
    x=w.float().view(-1,32)
    energy=x.square().sum(-1)
    peak=x.abs().amax(-1)
    rms=float(energy.double().mean().sqrt()/math.sqrt(32.))
    grouped=(energy/32).sqrt()/rms
    val,ids=peak.topk(6)
    return dict(rms=rms,max_ratio=float(val[0]/rms),group_rms_max=float(grouped.max()),
        top_index=ids.tolist(),peaks=(val/rms).tolist(),top_energy=float(energy[ids].sum()/energy.sum()),
        group_over={str(c):int((grouped>c).sum()) for c in (3,5,8,16,32,64)},
        concentration=float((energy[ids]/val.square()).mean()))

def error(w,packed,mode):
    x=w.float().view(-1,32)
    y=torch.from_numpy(codec.decode(mode,packed.numpy().tobytes())).reshape(-1,32).float().bfloat16().float()
    cost=(x-y).square().sum(-1)
    maxes,idx=cost.topk(6)
    return dict(energy=float(cost.sum()),relative=float(cost.sum()/x.square().sum()),worst=idx.tolist(),
        worst_share=float(maxes[0]/cost.sum()),top_share=float(maxes.sum()/cost.sum()),
        ratio=float(y[idx[0]].norm()/x[idx[0]].norm()),scale=float(x[idx[0]].abs().max()/x.square().mean().sqrt()))

def run(key):
    path=Path('.local/models')/key/'model.safetensors'
    out={}
    ctrl=read(Path('results')/('source-'+key+'.json'))
    if sha(path)!=ctrl['sha256']['model.safetensors']:raise ValueError('input')
    with safe_open(path,framework='pt',device='cpu') as src:
        for name in src.keys():
            if name.endswith('_proj.weight'):
                out[name]=measure(src.get_tensor(name))
    greatest=sorted(out,key=lambda k:out[k]['max_ratio'],reverse=True)
    for k in greatest[:10]:
        r=out[k]
        print(key,k,round(r['max_ratio'],2),round(r['group_rms_max'],2),round(r['top_energy'],5),r['group_over'],flush=True)
    atomic(Path('results')/('tails-'+key+'.json'),dict(key=key,version=sha(__file__),weights=ctrl['sha256'],matrices=out))

def audit(key,rid):
    path=Path('.local/models')/key/'model.safetensors'
    root=Path('.local/fitted')/key/rid
    meta=read(root/'walshlm.json')
    m=meta['mode']
    info=read(Path('results')/('tails-'+key+'.json'))
    names=sorted(info['matrices'],key=lambda k:info['matrices'][k]['max_ratio'],reverse=True)[:12]
    with safe_open(path,framework='pt',device='cpu') as src,safe_open(root/'packed.safetensors',framework='pt',device='cpu') as p:
        scores={k:error(src.get_tensor(k),p.get_tensor(k),m) for k in names}
    for k in names[:6]:print(m,k,scores[k],flush=True)
    atomic(Path('results')/('tail-error-'+rid+'.json'),dict(run=rid,key=key,mode=m,stats=scores))
if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    else:
        for key in sys.argv[1:]:run(key)
