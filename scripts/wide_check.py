"""Independent exact selector check on typical groups, large weights and the largest group norms."""
from pathlib import Path
import math,sys,time
import torch,numpy as np
from safetensors import safe_open
from walshlm import codec as c,wide
from walshlm.queue import atomic,read,sha

def legacy(x,scale,mode):
    ids=np.arange(65536)
    sign,step=c.signs_steps(mode,ids)
    z=np.abs((sign*x.astype('d')[None,:])@c.H)
    i=np.minimum(np.floor(z/(scale*step)),{'pair':2,'w4':7,'w2':1}[mode])
    if mode=='pair':
        p,q=np.split(i,2,axis=-1)
        a,b=np.split(z,2,axis=-1)
        corner=(p==2)&(q==2)
        p[corner&(a<=b)]=1
        q[corner&(a>b)]=1
    return np.square(z-(i+.5)*(scale*step)).sum(1)

def sample(key):
    source=Path('.local/models')/key/'model.safetensors'
    info=read(Path('results')/('tails-'+key+'.json'))
    n=read(Path('results')/('source-'+key+'.json'))['layers']
    rng=np.random.default_rng(4113)
    with safe_open(source,framework='pt',device='cpu') as src:
        for i in [0,n//2,n-1]:
            for proj in ['self_attn.o_proj','mlp.down_proj']:
                k=f'model.layers.{i}.{proj}.weight'
                w=src.get_tensor(k).float().view(-1,32)
                scale=float(np.float32(info['matrices'][k]['rms']))
                for label,idx in [('typical',rng.integers(len(w),size=3)),
                    ('peak',w.abs().amax(1).topk(3).indices),('energy',w.square().sum(1).topk(3).indices)]:
                    for j in idx:yield k,label,int(j),w[j].numpy(),scale

def check(key):
    path=Path('.local/wide-check')/key
    spec=dict(key=key,data=sha(Path('results')/('tails-'+key+'.json')),
              code={f:sha(f) for f in ('scripts/wide_check.py','walshlm/wide.py','walshlm/codec.py')})
    records=[]
    start=time.monotonic()
    for k,label,j,x,scale in sample(key):
        for mode in wide.MODES:
            a,b=legacy(x,scale,mode),wide.exhaustive(mode,x,scale)
            sid=b.argmin()
            blob=wide.encode(mode,x[None,:],[sid],scale)
            y=wide.decode(mode,blob)
            cost=float(np.square(y-x).sum())
            if not np.isclose(cost,b[sid],rtol=1.e-7,atol=1.e-12):raise ValueError((mode,cost,b[sid]))
            records.append(dict(name=k,kind=label,index=j,legacy=float(a.min()),wide=cost,mode=mode,
                    selector=int(sid),spacing=int(wide.slots(np.array([sid]))[0])))
    atomic(Path('results')/('wide-check-'+key+'.json'),dict(spec=spec,seconds=time.monotonic()-start,records=records))
    for mode in wide.MODES:
        for label in ('typical','peak','energy'):
            part=[r for r in records if r['kind']==label and r['mode']==mode]
            print(key,label,mode,sum(x['wide'] for x in part)/sum(x['legacy'] for x in part),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for k in sys.argv[1:]:check(k)
