"""Independent D4 and scalar selector searches on real blocks from six representative matrices."""
import sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from safetensors import safe_open
from walshlm.queue import atomic,read,sha,ident
from walshlm import codec as c
from scripts.feature_cache import prepare

def search(x,rms,mode,candidates):
    ids=np.asarray(candidates)
    signs,step=c.signs_steps(mode,ids)
    z=(signs*x)@c.H
    step=step*rms
    if mode=='w2':
        codes=np.clip(np.floor(z/step)+2,0,3)
        hat=(codes-1.5)*step
    else:
        size=256 if mode=='d4' else 512
        book=c.lattice(size)
        _,codes=trees[size].query((z/step).reshape(-1,4))
        hat=book[codes].reshape(-1,32)*step
    score=np.square(z-hat).sum(1)
    j=score.argmin()
    best=int(ids[j])
    # cKDTree may permute a tie. Confirm with the canonical ordered brute-force codebook.
    q=c.symbols(mode,x[None,:],np.array([best]),rms)
    data=c.serialize(mode,rms,[best],q)
    y=c.decode(mode,data).reshape(-1)
    if not np.isclose(((x-y)**2).sum(),score[j],rtol=1.e-5,atol=1.e-11):raise ValueError('inexact code')
    return best,float(score[j]/(x@x))

def run(key):
    features=prepare(key)
    src=Path('.local/models')/key/'model.safetensors'
    spec=dict(key=key,seed=182319,model=sha(src),script=sha(__file__),codec=sha('walshlm/codec.py'),
              matrices=6,groups_per_matrix=16,features=sha(features))
    rng=np.random.default_rng(spec['seed'])
    d=Path('.local/vectors')/ident(spec)
    rows=[]
    with safe_open(features,framework='pt',device='cpu') as feats,safe_open(src,framework='pt',device='cpu') as f:
        names=sorted(k[4:] for k in feats.keys() if k.startswith('cal.'))
        for name in names:
            w=f.get_tensor(name).float().numpy().reshape(-1,32)
            rms=float(np.float32(np.sqrt(np.mean(w.astype(float)**2))))
            idx=rng.choice(len(w),size=spec['groups_per_matrix'],replace=False)
            for i in idx:
                dst=d/(name+f'-{i}.json')
                if dst.exists():
                    rows.extend(read(dst))
                    continue
                x=w[i].astype(float)
                trial=[]
                for mode in ('w2','d4','d4x'):
                    for count in ([256] if mode=='d4x' else [256,65536]):
                        ids=np.arange(256)
                        if count==65536:ids=np.arange(65536)
                        elif mode!='d4x':ids=ids+256*((157*ids+53)&255)
                        start=time.perf_counter()
                        best,err=search(x,rms,mode,ids)
                        trial.append(dict(matrix=name,index=int(i),mode=mode,selectors=count,
                                selector=best,normalized_sse=err,seconds=time.perf_counter()-start))
                rows.extend(trial)
                atomic(dst,trial)
            print(key,name,'groups',len(rows)//5,flush=True)
    stats=[]
    for mode,n in [('w2',256),('d4',256),('d4x',256),('w2',65536),('d4',65536)]:
        a=[r for r in rows if r['mode']==mode and r['selectors']==n]
        stats.append(dict(mode=mode,selectors=n,mean=float(np.mean([r['normalized_sse'] for r in a])),
                          seconds=sum(r['seconds'] for r in a)))
    print(stats,flush=True)
    atomic(Path('results')/('vectors-'+key+'.json'),dict(spec=spec,metrics=stats,rows=rows))
if __name__=='__main__':
    trees={size:cKDTree(c.lattice(size)) for size in (256,512)}
    for k in sys.argv[1:]:run(k)
