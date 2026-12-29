"""Block coordinate optimization with a full uncentered Gram and exact BF16 acceptance."""
from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn.functional as F
from . import codec as c

@dataclass
class Proposal:
    weight: torch.Tensor
    ids: torch.Tensor
    codes: torch.Tensor
    scale: float
    mode: str

    def bytes(self):
        return c.serialize(self.mode,self.scale,self.ids.cpu().reshape(-1).numpy(),
            self.codes.cpu().reshape(-1,self.codes.shape[-1]).numpy())

def table(device):
    return dict(mask=torch.tensor(c.MASK,dtype=torch.float32,device=device),
        fwht=torch.tensor(c.W,dtype=torch.float32,device=device),
        step={k:torch.tensor(x,dtype=torch.float64,device=device) for k,x in c.STEPS.items()},
        f4=torch.tensor(c.F4,device=device),f8=torch.tensor(c.F8,device=device))

def nv_round(x,levels):
    edges=(levels[:-1]+levels[1:])*.5
    i=torch.searchsorted(edges,x.contiguous(),right=False)
    return i+((i%2==1)&(x==edges[i.clamp_max(len(edges)-1)]))

def candidate(w,ids,scale,mode,tab):
    """Return decoded [row, choice, coordinate] and the exact coordinate codes."""
    w=w.float()
    ids=ids.long()
    if mode=='nv':
        s=(tab['f8'][ids]*scale).unsqueeze(-1)
        alpha=torch.where(s==0,0.,w[:,None,:].abs()/s)
        # Sorted midpoints and RNE for E2M1. Integer comparisons avoid a large search table.
        q=((alpha>.25).int()+(alpha>=.75)+(alpha>1.25)+(alpha>=1.75)+
           (alpha>2.5)+(alpha>=3.5)+(alpha>5.))
        val=tab['f4'][q]*s
        neg=w[:,None,:].signbit()
        return torch.where(neg,-val,val).bfloat16(),(q+neg*8).byte()
    l,r=ids>>8,ids&255
    sign=torch.cat((tab['mask'][0][l],tab['mask'][1][r]),dim=-1)
    step=tab['step'][mode][(l+r)&15][...,None]*scale
    z=((sign*w[:,None,:]).reshape(-1,32)@tab['fwht']).view_as(sign)
    if mode=='pair':
        x,y=z.chunk(2,-1)
        a,b=x.abs(),y.abs()
        denom=step*math.sqrt(32.)
        i,j=(a/denom).clamp_max(2).int(),(b/denom).clamp_max(2).int()
        outside=(i==2)&(j==2)
        i=i-(outside&(a<=b)).int()
        j=j-(outside&(a>b)).int()
        q=i*3+j+8*(x<0)+16*(y<0)
        coeff=torch.cat((torch.where(x<0,-i-.5,i+.5),torch.where(y<0,-j-.5,j+.5)),-1)
    elif mode in ('w4','w2'):
        bias=8 if mode=='w4' else 2
        q=(torch.floor(z/(step*math.sqrt(32.)))+bias).clamp_(0,2*bias-1)
        coeff=q.float()-(bias-.5)
    else: raise ValueError(mode)
    y=(coeff.reshape(-1,32)@tab['fwht']).view_as(sign)*sign*(step/math.sqrt(32.))
    return y.float().bfloat16(),q.byte()

def matrix_scale(w,mode):
    if mode=='nv': v=float(np.float32(np.float32(w.abs().max().item())/np.float32(2688)))
    else:v=float(np.float32(w.double().square().mean().sqrt().item()))
    return v or 1.

def initialize(w,mode,choices,tab,scale=None):
    rows,dim=w.shape
    d=c.GROUP[mode]
    if dim%d: raise ValueError('fit expects aligned input width')
    scale=scale or matrix_scale(w,mode)
    x=w.reshape(-1,d)
    if mode=='nv':
        ids=nv_round(x.float().abs().amax(1)/6/scale,tab['f8'])
    else: ids=choices.reshape(len(x),-1)[:,0].long()&65535
    y,q=candidate(x,ids[:,None],scale,mode,tab)
    return Proposal(y.view_as(w),ids.view(rows,-1).int(),q.view(rows,dim//d,-1),scale,mode)

def norm(y,gamma,eps):
    x=y.float()
    return gamma*(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)).to(y.dtype)

def actual(x,w,base):
    y=F.linear(x,w)
    if base is not None:y.add_(base)
    return y

def moments(x,weight,goal,base,importance,gamma,eps,mix,damp=0.,shrink=0.,metric='full'):
    n,d=x.shape
    out=len(weight)
    # Stream FP32 local products into FP64 totals without centering.
    h=torch.zeros((d,d),dtype=torch.float64,device=x.device)
    g=torch.zeros((out,d),dtype=torch.float64,device=x.device)
    if metric=='weight':return torch.eye(d,device=x.device),torch.zeros_like(weight,dtype=torch.float32)
    if mix:
        gains=gamma.float().square()
        stabilize=gains+.05*gains.mean()
    total=importance.sum()
    for start in range(0,n,4096):
        sl=slice(start,start+4096)
        a=x[sl].float()
        imp=importance[sl,None].float()
        t=goal[sl].float()
        y=actual(x[sl],weight,base[sl] if base is not None else None).float()
        err=y-t
        if mix:
            inv=torch.rsqrt(y.square().mean(1,keepdim=True)+eps)
            z=y*inv
            b=(z-t*torch.rsqrt(t.square().mean(1,keepdim=True)+eps))*gains
            b=(b-z*(b*z).mean(1,keepdim=True))/stabilize
            if mix==1.:
                a=a*inv
                err=b
            else:
                rms2=(t.square().mean()+eps)
                err=err*(1-mix)+mix*b*inv*rms2
                h.add_((a.T@(a*(imp*mix*(inv.square()*rms2-1)))).double())
        h.add_((a.T@(a*imp)).double())
        g.add_((err.T@(a*imp)).double())
    h=(h/total).float()
    h=(h+h.T)*.5
    if metric=='diag':
        h=torch.diag(h.diag())
    elif shrink:
        h.lerp_(torch.diag(h.diag()),shrink)
    h.diagonal().add_(h.diagonal().mean()*damp)
    return h,(g/total).float()

def pick_rows(x,old,new,goal,base,importance,gamma,eps,mix):
    # Compare old, every candidate row, and their combination on decoded BF16 outputs.
    out=len(old.weight)
    costs=torch.zeros((3,out),device=x.device,dtype=torch.float64)
    def losses(y,t,imp):
        raw=(y.float()-t.float()).square()
        if mix:
            post=(norm(y,gamma,eps).float()-norm(t,gamma,eps).float()).square()
            if mix==1:raw=post
            else:raw=raw*(1-mix)/(t.float().square().mean()+eps)+post*mix/(norm(t,gamma,eps).float().square().mean()+eps)
        return (raw*imp[:,None]).sum(0,dtype=torch.float64)
    for start in range(0,len(x),4096):
        sl=slice(start,start+4096)
        for k,w in enumerate((old.weight,new.weight)):
            y=actual(x[sl],w,base[sl] if base is not None else None)
            costs[k]+=losses(y,goal[sl],importance[sl])
    accept=costs[1]<costs[0]
    if mix:
        combined=torch.where(accept[:,None],new.weight,old.weight)
        for start in range(0,len(x),4096):
            sl=slice(start,start+4096)
            y=actual(x[sl],combined,base[sl] if base is not None else None)
            costs[2]+=losses(y,goal[sl],importance[sl])
        totals=costs.sum(1)
        accept=torch.where(totals[2]<totals[:2].min(),accept,totals[1]<totals[0])
        after=totals.min()
    else:after=costs[:2].min(0).values.sum()
    result=Proposal(torch.where(accept[:,None],new.weight,old.weight),torch.where(accept[:,None],new.ids,old.ids),
                    torch.where(accept[:,None,None],new.codes,old.codes),old.scale,old.mode)
    return result,torch.stack((costs[0].sum(),costs[1].sum(),after,accept.sum()))

def sweep(w,prior,choices,h,g,tab,passes=1):
    """Maintain the cross-block gradient after every Gauss–Seidel update."""
    d=c.GROUP[prior.mode]
    rows,dim=w.shape
    ids=prior.ids.clone()
    codes=prior.codes.clone()
    y=prior.weight.clone()
    grad=g.clone()
    row=torch.arange(rows,device=w.device)
    b=dim//d
    if prior.mode=='nv':nv=torch.arange(1,127,device=w.device).expand(rows,-1)
    else:choices=choices.reshape(rows,b,-1)
    for iteration in range(passes):
        for j in (range(b) if iteration%2==0 else reversed(range(b))):
            sl=slice(j*d,j*d+d)
            cand=nv if prior.mode=='nv' else choices[:,j,:].long()&65535
            values,q=candidate(w[:,sl],cand,prior.scale,prior.mode,tab)
            delta=values.float()-y[:,None,sl].float()
            curvature=delta.reshape(-1,d)@h[sl,sl]
            cost=(delta*(curvature.view_as(delta)+2*grad[:,None,sl])).sum(-1)
            best,at=cost.min(1)
            accept=best<0
            move=delta[row,at]*accept[:,None]
            grad.addmm_(move,h[sl,:])
            y[:,sl]=torch.where(accept[:,None],values[row,at],y[:,sl])
            ids[:,j]=torch.where(accept,cand[row,at],ids[:,j])
            codes[:,j]=torch.where(accept[:,None],q[row,at],codes[:,j])
    return Proposal(y,ids,codes,prior.scale,prior.mode)

def optimize(w,prior,choices,x,goal,base,importance,tab,gamma=None,eps=1.e-5,mix=0.,passes=1,metric='full',damp=0.,shrink=0.):
    if metric=='weight':
        h=torch.eye(w.shape[1],device=w.device)
        g=prior.weight.float()-w.float()
        p=sweep(w,prior,choices,h,g,tab,passes)
        costs=torch.stack([((v.float()-w.float())**2).double().sum() for v in (prior.weight,p.weight)])
        return p,torch.stack((costs[0],costs[1],costs[1],(p.ids!=prior.ids).any(1).sum()))
    h,g=moments(x,prior.weight,goal,base,importance,gamma,eps,mix,damp,shrink,metric)
    if metric=='diag':
        g=(prior.weight.float()-w.float())*h.diagonal()
    p=sweep(w,prior,choices,h,g,tab,passes)
    return pick_rows(x,prior,p,goal,base,importance,gamma,eps,mix)
