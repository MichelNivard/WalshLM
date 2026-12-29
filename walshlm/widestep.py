"""Rescreen high-range groups and fit wide-format legal candidates under the original Gram."""
import math
import numpy as np
import torch
from . import fit,wide,codec
from .screen import transform,_scan

def exponent(ids):
    left=ids>>8
    return (((left+ids)&15)==15)*(left//16-3).clamp_min(0)

def propose(w,ids,scale,mode,table):
    if 'exp' not in table:table['exp']=torch.tensor(wide.EXP,device=w.device)
    adjusted=(table['exp'][exponent(ids)]*scale).unsqueeze(-1)
    return fit.candidate(w,ids,adjusted,mode,table)

def search(x,rms,mode,keep=128):
    # Reuse the validated 16x16 transform and score kernel on 13 disjoint selector partitions.
    code={'w4':1,'pair':2,'w2':3}[mode]
    device=x.device
    table=torch.tensor(wide.spacings(mode)*rms*math.sqrt(32),device=device,dtype=torch.float32)
    order=((torch.arange(16,device=device)*157)&15)[None,:]+16*torch.arange(16,device=device)[:,None]
    order=order.flatten()
    errors=[]
    ids=[]
    for part in x.split(1024):
        a,b,left=transform(part,256)
        positions=torch.argsort(left)[order]
        a=a.reshape(len(part),16,256).index_select(2,positions)
        loss=torch.empty(len(part),65536,device=device)
        for j in range(13):
            start=0 if j==0 else (3+j)*16
            n=64 if j==0 else 16
            step=torch.cat((table[:15],table[15+j:16+j]))
            buf=torch.empty((len(part),n*256),device=device)
            _scan[(len(part),n//4)](a[:,:,start:start+n].contiguous(),b,step,buf,code,n,4)
            loss[:,start*256:(start+n)*256]=buf
        val,idx=torch.topk(loss,keep,dim=-1,largest=False,sorted=True)
        ids.append((order[idx>>8]*256+(idx&255)).to(torch.int32))
        errors.append(val/32.)
    return torch.cat(ids),torch.cat(errors)

def rerank(w,old,scale,mode,keep=128):
    x=w.float().reshape(-1,32)
    first=old[:,0].int()&65535
    mask=((x.square().sum(-1)>32*(1.45*scale)**2)|(x.abs().amax(-1)>5*scale)|(exponent(first)>0))
    indices=mask.nonzero().flatten()
    vals=old[:,:keep].clone()
    # Do not silently reinterpret a legacy selector. Suppress every reassigned ID.
    for block in vals.split(32768):
        v=block.int()&65535
        block.copy_(torch.where(exponent(v)>0,block[:,:1],block))
    if len(indices):
        ids,loss=search(x[indices],scale,mode,keep)
        vals[indices]=ids.short()
    return vals,len(indices)

def initialize(w,mode,choices,tab,scale):
    rows,dim=w.shape
    x=w.reshape(-1,32)
    ids=choices[:,0].long()&65535
    y,q=propose(x,ids[:,None],scale,mode,tab)
    return fit.Proposal(y.view_as(w),ids.view(rows,dim//32).int(),q.view(rows,dim//32,-1),scale,mode)

def sweep(w,prior,choices,h,g,tab):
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
        values,q=propose(w[:,sl],cand,prior.scale,prior.mode,tab)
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

def optimize(w,prior,choices,x,t,b,imp,tab,gamma=None,eps=1.e-5,mix=0.):
    h,g=fit.moments(x,prior.weight,t,b,imp,gamma,eps,mix)
    trial=sweep(w,prior,choices,h,g,tab)
    return fit.pick_rows(x,prior,trial,t,b,imp,gamma,eps,mix)
