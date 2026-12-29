"""Fixed orthogonal, unrotated and activation-guided basis controls with shared transforms."""
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from scipy.fft import dct
from safetensors import safe_open
import sys,time
from walshlm import codec as c
from walshlm.queue import atomic,read,sha
from scripts.feature_cache import prepare
from scripts.round1 import get_search

def approximate(x,mode,step):
    bias={'w4':8,'w2':2,'pair':3}[mode]
    a=x/step
    if mode=='pair':
        l,r=np.split(abs(a),2,axis=-1)
        u,v=np.minimum(2,np.floor(l)),np.minimum(2,np.floor(r))
        both=(u==2)&(v==2)
        u[both&(l<=r)]=1
        v[both&(l>r)]=1
        coeff=np.copysign(np.concatenate((u,v),axis=-1)+.5,a)
        clipped=np.concatenate((l>=3,r>=3),axis=-1)|np.concatenate((both,both),axis=-1)
    else:
        coeff=np.clip(np.floor(a),-bias,bias-1)+.5
        clipped=abs(a)>=bias
    return coeff*step,clipped

def run(key):
    rng=np.random.default_rng(4265)
    features=prepare(key)
    search=get_search(key)
    source=Path('.local/models')/key/'model.safetensors'
    out=[]
    with safe_open(features,framework='pt',device='cpu') as feats,safe_open(source,framework='pt',device='cpu') as f:
        names=sorted(k[4:] for k in feats.keys() if k.startswith('cal.'))
        for name in names:
            w=f.get_tensor(name).float().numpy()
            rows=np.sort(rng.choice(len(w),32,replace=False))
            a=w[rows].astype('d')
            rms=float(np.float32(np.sqrt(np.mean(w.astype(float)**2))))
            h=feats.get_tensor('cal.'+name).numpy().astype('d')
            dev=feats.get_tensor('dev.'+name).numpy().astype('d')
            mat,dim=w.shape
            def record(mode,label,pred,payload,side,elapsed,concentration=None,clipped=None):
                e=c.as_float(c.bf16(pred)).astype('d')-a
                def error(gram):
                    return float(np.sum((e@gram)*e)/np.sum((a@gram)*a))
                out.append(dict(name=name,mode=mode,algorithm=label,sample_rows=len(a),
                        weight=float(np.sum(e*e)/np.sum(a*a)),cal=error(h),dev=error(dev),
                        projected_matrix_bytes=int(payload+side+4),additional_bytes=int(side),seconds=elapsed,
                        peak_energy_fraction=concentration,clipped_fraction=clipped))
            start=time.perf_counter()
            scale=float(np.float32(abs(w).max()/np.float32(2688)))
            ids,q=c.nv_codes(a,scale)
            nv=c.serialize('nv',scale,ids,q)
            record('nv','original NVFP4',c.decode('nv',nv,a.shape),w.size*9//16,0,time.perf_counter()-start)
            shards=[search.load(s['index']) for s in search.done if s['name'].split('@')[0]==name]
            for mode in ('w2','pair','w4'):
                ids=np.concatenate([s[mode][:,0].numpy().astype('u2') for s in shards]).reshape(mat,-1)[rows].ravel()
                start=time.perf_counter()
                packed=c.encode(mode,a,ids,rms)
                record(mode,'per-block Walsh',c.decode(mode,packed,a.shape),w.size*c.BLOCK_BYTES[mode]//32,
                       0,time.perf_counter()-start)
                for basis,width in [('unrotated',32),('Walsh',16),('Walsh',32),('Walsh',64),
                                    ('cosine',32),('shared signed Walsh',32),('variance spread',32)]:
                    start=time.perf_counter()
                    order=np.arange(dim)
                    sign=np.ones(width)
                    side=0
                    T=np.eye(width)
                    if basis=='cosine':T=dct(T,norm='ortho',axis=1)
                    elif basis!='unrotated':T=hadamard(width)/np.sqrt(width)
                    if basis in ('shared signed Walsh','variance spread'):
                        sign=np.r_[c.MASK[0,108],c.MASK[1,181]]
                    if basis=='variance spread':
                        order=np.argsort(-np.diag(h),kind='stable').reshape(width,-1).T.ravel()
                        side=dim*2
                    z=(a[:,order].reshape(-1,width)*sign)@T
                    if not np.allclose((z*z).sum(),(a*a).sum(),rtol=1.e-12):raise ValueError('basis energy')
                    y,clip=approximate(z[:,None,:],mode,rms*c.STEPS[mode][None,:,None])
                    j=np.square(z[:,None,:]-y).sum(-1).argmin(-1)
                    best=y[np.arange(len(y)),j]
                    inverse=((best@T.T)*sign).reshape(a.shape)[:,np.argsort(order)]
                    bits={'w2':2,'pair':2.5,'w4':4}[mode]
                    payload=mat*int(np.ceil((dim*bits+dim//width*4)/8))
                    record(mode,basis+str(width),inverse,payload,side,time.perf_counter()-start,
                           float(np.sum((z*z).max(1))/np.sum(z*z)),float(clip[np.arange(len(y)),j].mean()))
            print(key,name,flush=True)
    atomic(Path('results')/('bases-'+key+'.json'),dict(features=sha(features),rows=out,seed=4265,
           model=sha(source),script=sha(__file__),search=search.path.name))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
