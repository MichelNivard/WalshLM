"""Data-free 4-bit paper control, arXiv 2410.10714v2, sections 3.1–3.4."""
import json, time, math
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from safetensors import safe_open


def basis():
    # Row-major order follows the example V(4) in Figure 3.
    state=np.arange(1,65536,dtype=np.int32)
    values=[]
    for _ in range(24):
        bit=(state ^ (state>>1) ^ (state>>3) ^ (state>>12)) & 1
        state=(state>>1) | (bit<<15)
        values.append((state-32768)/32767.)
    u=np.stack(values,1).reshape(-1,8,3).copy()
    return u,np.linalg.pinv(u,rcond=1e-12)

def quant(t):
    m=np.abs(t).max(-1)
    e=np.clip(np.frexp(m)[1]-1,-8,7)
    e=np.where(m==0,-8,e)
    q=np.clip(np.rint(np.ldexp(t,-e[...,None])),-8,7)
    return q,e

def oracle(x,u,a):
    result=[]
    for v in x:
        q,e=quant(a @ v.astype('d'))
        y=np.einsum('bcp,bp->bc',u,np.ldexp(q,e[:,None]))
        err=((y-v)**2).sum(1)
        result.append((1+int(err.argmin()),float(err.min())))
    return np.array(result)

def pack(x,ids,a):
    seeds=np.asarray(ids,dtype=np.int64)
    assert np.all((seeds>0)&(seeds<=65535))
    q,e=quant(np.einsum('bij,bj->bi',a[seeds-1],x))
    word=seeds | ((e.astype('int64')&15)<<16)
    for k in range(3): word|=(q[:,k].astype('int64')&15)<<(20+4*k)
    return word.astype('<u4')

def decode(words,u):
    v=np.asarray(words,dtype=np.uint32).reshape(-1)
    ids=(v&65535).astype('int64')
    if (ids==0).any(): raise ValueError('reserved seed')
    nibble=(((v[:,None]>>np.array([16,20,24,28],np.uint32))&15).astype('i')+8)%16-8
    return np.einsum('bij,bj->bi',u[ids-1],np.ldexp(nibble[:,1:].astype(float),nibble[:,:1]))

@triton.jit
def _search(X,A,U,E,I,N:tl.constexpr,B:tl.constexpr,S:tl.constexpr):
    ix=tl.program_id(0)*B+tl.arange(0,B)
    s=tl.program_id(1)*S+tl.arange(0,S)
    t0=tl.full((B,S),0.,tl.float32)
    t1=tl.full((B,S),0.,tl.float32)
    t2=tl.full((B,S),0.,tl.float32)
    for k in tl.static_range(8):
        x=tl.load(X+ix*8+k,ix<N,0.)
        t0+=x[:,None]*tl.load(A+k*65536+s)[None,:]
        t1+=x[:,None]*tl.load(A+(8+k)*65536+s)[None,:]
        t2+=x[:,None]*tl.load(A+(16+k)*65536+s)[None,:]
    maximum=tl.maximum(tl.abs(t0),tl.maximum(tl.abs(t1),tl.abs(t2)))
    shift=tl.maximum(-8,tl.minimum(7,(maximum.to(tl.int32,bitcast=True)>>23)-127))
    scale=((shift+127)<<23).to(tl.float32,bitcast=True)
    inv=((127-shift)<<23).to(tl.float32,bitcast=True)
    y0=tl.minimum(7.,tl.maximum(-8.,libdevice.nearbyint(t0*inv)))*scale
    y1=tl.minimum(7.,tl.maximum(-8.,libdevice.nearbyint(t1*inv)))*scale
    y2=tl.minimum(7.,tl.maximum(-8.,libdevice.nearbyint(t2*inv)))*scale
    err=tl.full((B,S),0.,tl.float32)
    for k in tl.static_range(8):
        x=tl.load(X+ix*8+k,ix<N,0.)
        d=tl.load(U+(k*3)*65536+s)[None,:]*y0-x[:,None]
        d+=tl.load(U+(k*3+1)*65536+s)[None,:]*y1
        d+=tl.load(U+(k*3+2)*65536+s)[None,:]*y2
        err+=d*d
    err=tl.where(s[None,:]==65535,float('inf'),err)
    val,loc=tl.min(err,axis=1,return_indices=True)
    out=ix*(65536//S)+tl.program_id(1)
    tl.store(E+out,val,ix<N)
    tl.store(I+out,loc+tl.program_id(1)*S+1,ix<N)

def tables(u,a,device):
    def gpu(x):
        arr=np.pad(x.reshape(65535,-1).T,((0,0),(0,1))).astype('f')
        return torch.from_numpy(arr).contiguous().to(device)
    return gpu(u),gpu(a)

def select(x,table,b=8,s=256):
    u,a=table
    n=len(x)
    w=torch.as_tensor(x,dtype=torch.float32,device=a.device).contiguous()
    e=torch.empty((n,65536//s),device=a.device)
    ids=torch.empty_like(e,dtype=torch.int32)
    _search[(triton.cdiv(n,b),65536//s)](w,a,u,e,ids,n,b,s)
    idx=e.argmin(1,keepdim=True)
    return ids.gather(1,idx).flatten().cpu().numpy()

def test(device='cuda'):
    u,a=basis()
    tab=tables(u,a,device)
    x=np.random.default_rng(42).normal(size=(41,8)).astype('f')*.08
    x[0]=0
    x[1]=[1,-1]*4
    x[2]*=1e-3
    x=torch.from_numpy(x).bfloat16().float().numpy()
    ref=oracle(x,u,a)
    for block,seed in [(8,256),(16,128),(4,256)]:
        ids=select(x,tab,block,seed)
        packed=pack(x,ids,a)
        err=((decode(packed,u)-x)**2).sum(1)
        regret=err-ref[:,1]
        print('oracle',block,seed,'n',len(x),'same',int((ids==ref[:,0]).sum()),'max regret',float(regret.max()),flush=True)
        assert np.allclose(err,ref[:,1],rtol=1e-4,atol=1e-9)
        big=np.tile(x,(128,1))
        select(big,tab,block,seed)
        start=time.perf_counter()
        for _ in range(4): select(big,tab,block,seed)
        t=(time.perf_counter()-start)/4
        print('timing',block,seed,'s',t,'groups/s',len(big)/t,flush=True)

def work(run):
    cfg=run.cfg
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    assert props.gcnArchName.startswith('gfx1100')
    u,a=basis()
    tab=tables(u,a,device)
    shard=cfg['groups']
    i=0
    with safe_open(cfg['weights'],framework='pt',device='cpu') as src:
        names=sorted((n for n in src.keys() if n.endswith('_proj.weight')),key=lambda k:(int(k.split('.')[2]),k))
        for name in names:
            w=src.get_tensor(name).float().reshape(-1,8).numpy()
            for j in range(0,len(w),shard):
                key=f'{name}@{j}'
                if i<len(run.done):
                    assert run.done[i]['name']==key
                else:
                    run.current=key
                    t0=time.perf_counter()
                    x=w[j:j+shard]
                    ids=select(x,tab,cfg['B'],cfg['S'])
                    p=pack(x,ids,a)
                    y=decode(p,u)
                    run.commit(key,dict(words=torch.from_numpy(p.view('i'))),
                            sse=float(((y-x)**2).sum()),groups=len(x),seconds=time.perf_counter()-t0)
                i+=1
    assert len(run.done)==i
    return dict(matrices=len(names),groups=sum(m['metrics']['groups'] for m in run.done))

if __name__=='__main__': test()
