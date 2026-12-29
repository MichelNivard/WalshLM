"""Selector screening by the decomposition H32 = [[H16,H16],[H16,-H16]]."""
import math,time
import numpy as np
import torch,triton
import triton.language as tl
from . import codec as c

@triton.jit
def _scan(A,B,Steps,Out,MODE:tl.constexpr,L:tl.constexpr,NS:tl.constexpr):
    group=tl.program_id(0)
    left=tl.program_id(1)*NS+tl.arange(0,NS)
    right=tl.arange(0,256)
    # A and B store unnormalized length-16 dot products.
    aindex=(group*16)*L+left
    bindex=group*16*256+right
    slot=((left[:,None]*157)+right[None,:])&15
    spacing=tl.load(Steps+slot)
    inv=1.0/spacing
    err=tl.full((NS,256),0.,tl.float32)
    for k in tl.static_range(16):
        a=tl.load(A+aindex+k*L)
        b=tl.load(B+bindex+k*256)
        x=tl.abs(a[:,None]+b[None,:])
        y=tl.abs(a[:,None]-b[None,:])
        if MODE==2:
            i=tl.minimum(2.,tl.floor(x*inv))
            j=tl.minimum(2.,tl.floor(y*inv))
            both=(i==2.)&(j==2.)
            i=tl.where(both&(x<=y),1.,i)
            j=tl.where(both&(x>y),1.,j)
        else:
            i=tl.minimum(7. if MODE==1 else 1.,tl.floor(x*inv))
            j=tl.minimum(7. if MODE==1 else 1.,tl.floor(y*inv))
        dx=(i+.5)*spacing-x
        dy=(j+.5)*spacing-y
        err+=dx*dx+dy*dy
    tl.store(Out+((group*L+left[:,None])*256+right[None,:]),err)

def transform(x,l):
    assert x.ndim==2 and x.shape[1]==32 and x.dtype==torch.float32
    idx=(torch.arange(l,device=x.device)*157)%256
    masks=torch.as_tensor(c.MASK,device=x.device,dtype=torch.float32)
    walsh=torch.as_tensor(c.W[:16,:16],device=x.device,dtype=torch.float32)
    def half(y,sign):
        matrix=(walsh[:,None,:]*sign[None,:,:]).reshape(-1,16).T
        return y.contiguous()@matrix
    return half(x[:,:16],masks[0][idx]),half(x[:,16:],masks[1]),idx

def screen(x,rms,modes=('w4','pair','w2'),l=256,keep=128,tile=2048,ns=4):
    if l%ns or not 1<=l<=256 or not 0<keep<=256*l: raise ValueError('bad search dimensions')
    storage={m:[] for m in modes}
    for v in x.split(tile):
        a,b,left=transform(v,l)
        errors=torch.empty((len(v),l*256),device=x.device)
        for mode in modes:
            step=torch.as_tensor(c.STEPS[mode]*(rms*math.sqrt(32.)),dtype=torch.float32,device=x.device)
            _scan[(len(v),l//ns)](a,b,step,errors,{'w4':1,'pair':2,'w2':3}[mode],l,ns)
            vals,idx=torch.topk(errors,keep,dim=-1,largest=False,sorted=True)
            codes=left[idx>>8]*256+(idx&255)
            storage[mode].append((codes.to(torch.int32),vals/32))
    return {m:tuple(torch.cat(t) for t in zip(*parts)) for m,parts in storage.items()}

def exhaustive_sample(x,rms,mode):
    # Independent NumPy enumeration using actual coefficients and reconstruction.
    ids=np.arange(65536)
    sign,step=c.signs_steps(mode,ids)
    z=(x[None,:].astype(float)*sign)@c.H
    a=abs(z)/(step*rms)
    if mode=='pair':
        p,q=np.split(a,2,axis=1)
        i,j=np.minimum(2,np.floor(p)),np.minimum(2,np.floor(q))
        both=(i==2)&(j==2)
        i[both&(p<=q)]=1
        j[both&(p>q)]=1
        u=np.concatenate((i,j),1)+.5
    else:
        u=np.minimum(7 if mode=='w4' else 1,np.floor(a))+.5
    return np.square(np.abs(z)-u*(step*rms)).sum(1)

def validate(x,rms,modes):
    gpu=screen(x,rms,modes)
    for mode,(ids,errs) in gpu.items():
        stats=[]
        for i,v in enumerate(x.cpu().numpy()):
            ref=exhaustive_sample(v,rms,mode)
            chosen=ids[i].cpu().numpy()
            np.testing.assert_allclose(ref[chosen],errs[i].cpu().numpy(),rtol=3e-4,atol=2e-8)
            regret=ref[chosen[0]]-ref.min()
            assert regret<=max(2e-8,ref.min()*1e-4),regret
            stats.append(len(set(chosen)&set(ref.argsort()[:128]))/128)
        print(mode,'verified exhaustive sample',len(x),'top128 recall',np.mean(stats),flush=True)
