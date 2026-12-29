"""Requantize a block conditional on the current error in all blocks of its row."""
import math
import torch
from . import codec,fit

def vector_candidate(w,ids,scale,mode,tab):
    ids=ids.long()
    if mode=='d4x':
        r=ids&255
        l=(157*r+53)&255
        slot=r&15
        size=512
    elif mode=='d4':
        l,r=ids>>8,ids&255
        slot=(l+r)&15
        size=256
    else:raise ValueError(mode)
    sign=torch.cat((tab['mask'][0][l],tab['mask'][1][r]),dim=-1)
    step=tab['step'][mode][slot][...,None]*scale
    z=((sign*w.float()[:,None,:]).reshape(-1,32)@tab['fwht']).view_as(sign)
    if mode not in tab:
        book=torch.tensor(codec.lattice(size),device=w.device,dtype=torch.float32)
        tab[mode]=(book,book.square().sum(1))
    book,norm=tab[mode]
    target=(z/(step*math.sqrt(32))).float().reshape(-1,4)
    q=torch.cat([(norm-2*(a@book.T)).argmin(1) for a in target.split(32768)])
    coeff=book[q].view(-1,32)
    y=(coeff@tab['fwht']).view_as(sign)*sign*(step/math.sqrt(32.))
    return y.float().bfloat16(),q.view(*ids.shape,8).short()

def propose(w,ids,scale,mode,tab):
    if mode in ('d4','d4x'):return vector_candidate(w,ids,scale,mode,tab)
    return fit.candidate(w,ids,scale,mode,tab)

def start(w,mode,choices,tab,scale=None):
    if mode not in ('d4','d4x'):return fit.initialize(w,mode,choices,tab,scale)
    scale=scale or fit.matrix_scale(w,mode)
    rows,dim=w.shape
    x=w.reshape(-1,32)
    ids=choices.reshape(len(x),-1)[:,0].long()&(255 if mode=='d4x' else 65535)
    result=[]
    codes=[]
    for a,b in zip(x.split(8192),ids.split(8192)):
        v,q=propose(a,b[:,None],scale,mode,tab)
        result.append(v)
        codes.append(q)
    return fit.Proposal(torch.cat(result).view_as(w),ids.view(rows,-1).int(),
                        torch.cat(codes).view(rows,dim//32,8),scale,mode)

def condition(h,d,direction):
    # Regularization applies only to proposals. Acceptance still uses the original Gram.
    if direction=='nearest':return None
    local=h.unfold(0,d,d).unfold(1,d,d).diagonal(dim1=0,dim2=1).permute(2,0,1).contiguous()
    diag=local.diagonal(dim1=-2,dim2=-1)
    jitter=diag.mean(1,keepdim=True).clamp_min(1.e-16)*.001
    if direction=='diagonal':return torch.diag_embed(1/(diag+jitter))
    if direction not in ('conditional','alternate','feedback'):raise ValueError(direction)
    return torch.linalg.inv(local+torch.diag_embed(jitter.expand_as(diag)))

def sweep(w,prior,choices,h,g,tab,passes=1,direction='conditional',fraction=1.,reverse=False):
    mode=prior.mode
    rows,dim=w.shape
    d=codec.GROUP[mode]
    blocks=dim//d
    inverse=condition(h,d,direction)
    ids,codes,y=prior.ids.clone(),prior.codes.clone(),prior.weight.clone()
    grad=g.clone()
    row=torch.arange(rows,device=w.device)
    if mode=='nv':nv=torch.arange(1,127,device=w.device).expand(rows,-1)
    else:choices=choices.reshape(rows,blocks,-1)
    for it in range(passes):
        for j in (reversed(range(blocks)) if bool(it%2)^reverse else range(blocks)):
            sl=slice(j*d,j*d+d)
            cand=nv if mode=='nv' else choices[:,j,:].long()&(255 if mode=='d4x' else 65535)
            before=y[:,sl].float()
            direct=w[:,sl].float()
            if inverse is not None:
                target=before-grad[:,sl]@inverse[j]
                aim=direct+(target-direct)*fraction
            else:aim=direct
            if direction=='feedback':cand=ids[:,j:j+1].long()
            if direction=='alternate':
                v,q=propose(direct,cand,prior.scale,mode,tab)
                alt=torch.cat([ids[:,j:j+1].long(),cand[:,:min(cand.shape[1],16)]],1)
                v2,q2=propose(aim,alt,prior.scale,mode,tab)
                v,q,cand=torch.cat([v,v2],1),torch.cat([q,q2],1),torch.cat([cand,alt],1)
            else:v,q=propose(aim,cand,prior.scale,mode,tab)
            delta=v.float()-before[:,None,:]
            cost=(delta*((delta.reshape(-1,d)@h[sl,sl]).view_as(delta)+2*grad[:,None,sl])).sum(-1)
            val,at=cost.min(1)
            ok=val<0
            move=delta[row,at]*ok[:,None]
            grad.addmm_(move,h[sl,:])
            y[:,sl]=torch.where(ok[:,None],v[row,at],y[:,sl])
            ids[:,j]=torch.where(ok,cand[row,at],ids[:,j])
            codes[:,j]=torch.where(ok[:,None],q[row,at],codes[:,j])
    return fit.Proposal(y,ids,codes,prior.scale,mode)
