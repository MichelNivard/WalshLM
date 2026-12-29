"""Calibrate within the selector and exponent budget chosen for each group."""
import torch
from . import fit,widestep,page,pagestep

def propose(w,ids,scale,mode,table,extra):
    if extra is None:return widestep.propose(w,ids,scale,mode,table)
    s=pagestep.weights(extra,scale).reshape(len(w),1,1)
    return fit.candidate(w,ids,s,mode,table)

def pack(answer,extra):
    if extra is None:return answer.bytes()
    return page.pack(answer.mode,answer.scale,answer.ids.cpu().numpy(),answer.codes.cpu().numpy(),
                     extra.cpu().numpy())

def initialize(w,mode,choices,tab,scale,extra):
    rows,dim=w.shape
    x=w.reshape(-1,32)
    ids=choices[:,0].long()&65535
    y,q=propose(x,ids[:,None],scale,mode,tab,extra)
    return fit.Proposal(y.view_as(w),ids.view(rows,dim//32).int(),q.view(rows,dim//32,-1),scale,mode)

def sweep(w,prior,choices,h,g,tab,extra):
    rows,dim=w.shape
    ids=prior.ids.clone()
    codes=prior.codes.clone()
    y=prior.weight.clone()
    grad=g.clone()
    row=torch.arange(rows,device=w.device)
    choices=choices.reshape(rows,dim//32,-1)
    for j in range(dim//32):
        sl=slice(32*j,32*j+32)
        cand=choices[:,j,:].long()&65535
        values,q=propose(w[:,sl],cand,prior.scale,prior.mode,tab,None if extra is None else extra.view(rows,-1)[:,j])
        delta=values.float()-y[:,None,sl].float()
        curvature=delta.reshape(-1,32)@h[sl,sl]
        cost=(delta*(curvature.view_as(delta)+2*grad[:,None,sl])).sum(-1)
        best,at=cost.min(1)
        accept=best<0
        move=delta[row,at]*accept[:,None]
        grad.addmm_(move,h[sl,:])
        y[:,sl]=torch.where(accept[:,None],values[row,at],y[:,sl])
        ids[:,j]=torch.where(accept,cand[row,at],ids[:,j])
        codes[:,j]=torch.where(accept[:,None],q[row,at],codes[:,j])
    return fit.Proposal(y,ids,codes,prior.scale,prior.mode)

def optimize(w,prior,choices,x,t,b,imp,tab,extra,gamma=None,eps=1.e-5,mix=0.):
    h,g=fit.moments(x,prior.weight,t,b,imp,gamma,eps,mix)
    trial=sweep(w,prior,choices,h,g,tab,extra)
    return fit.pick_rows(x,prior,trial,t,b,imp,gamma,eps,mix)
