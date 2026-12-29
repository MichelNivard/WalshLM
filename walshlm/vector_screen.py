"""Shortlist D4x selectors using all complete shells, then re-rank with the full book."""
import math
import torch
import triton
import triton.language as tl
from . import codec
from .refine import vector_candidate

@triton.jit
def _shells(Z,Steps,Out):
    g=tl.program_id(0)
    r=tl.arange(0,256)
    step=tl.load(Steps+(r&15))
    total=tl.full((256,),0.,tl.float32)
    for k in tl.static_range(8):
        p=Z+(g*32+k*4)*256+r
        x=tl.abs(tl.load(p))
        y=tl.abs(tl.load(p+256))
        z=tl.abs(tl.load(p+512))
        w=tl.abs(tl.load(p+768))
        u,v=tl.maximum(x,y),tl.minimum(x,y)
        s,t=tl.maximum(z,w),tl.minimum(z,w)
        a,d=tl.maximum(u,s),tl.minimum(v,t)
        l,h=tl.minimum(u,s),tl.maximum(v,t)
        b,c=tl.maximum(l,h),tl.minimum(l,h)
        # Sorted magnitudes maximize the scalar product over permutations.
        # Minimize squared error after removing the shared ||z||^2 term.
        score=(a+b)-step
        score=tl.maximum(score,tl.maximum(2*a,a+b+c+d)-2*step)
        score=tl.maximum(score,2*a+b+c-3*step)
        score=tl.maximum(score,2*(a+b)-4*step)
        score=tl.maximum(score,tl.maximum(3*a+b,2*(a+b)+c+d)-5*step)
        score=tl.maximum(score,tl.maximum(3*a+b+c+d,2*(a+b+c))-6*step)
        total+=score
    tl.store(Out+g*256+r,step*total)

def shortlist(w,scale,tab,keep=8):
    if not 1<=keep<=256:raise ValueError(keep)
    if 'd4x_transform' not in tab:
        r=torch.arange(256,device=w.device)
        masks=torch.cat([tab['mask'][0][(157*r+53)&255],tab['mask'][1][r]],1)
        tab['d4x_transform']=(tab['fwht'][:,:,None]*masks.T[:,None,:]).reshape(32,-1)
    step=(tab['step']['d4x']*(scale*math.sqrt(32))).float()
    result=[]
    for x in w.reshape(-1,32).split(2048):
        z=x.float()@tab['d4x_transform']
        score=torch.empty((len(x),256),device=w.device)
        _shells[(len(x),)](z,step,score)
        result.append(score.topk(keep,dim=-1).indices.short())
    return torch.cat(result)

def rank(w,ids,scale,tab):
    result=[]
    x=w.reshape(-1,32)
    if len(x)!=len(ids):raise ValueError('bad shortlist shape')
    for a,b in zip(x.split(512),ids.split(512)):
        v,_=vector_candidate(a,b,scale,'d4x',tab)
        loss=(a[:,None,:].float()-v.float()).square().sum(2)
        result.append(b.gather(1,loss.argsort(1)))
    return torch.cat(result)
