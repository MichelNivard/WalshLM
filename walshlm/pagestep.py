"""Compute the exact additive page allocation for a fixed proposed exponent per group."""
import math
import torch
from . import codec,page,screen

def errors(x,scale,mode):
    a,b,left=screen.transform(x,256)
    step=torch.tensor(codec.STEPS[mode]*(scale*math.sqrt(32.)),dtype=torch.float32,device=x.device)
    cost=torch.empty((len(x),256*256),device=x.device)
    screen._scan[(len(x),64)](a,b,step,cost,{'w4':1,'pair':2,'w2':3}[mode],256,4)
    return cost.view(len(x),256,256).index_select(1,torch.argsort(left)).view(len(x),65536)/32

def exact(pages,scale,mode,keep=128):
    if pages.shape[1:]!=(32,32) or len(pages)>8:raise ValueError('page tile')
    x=pages.float().reshape(-1,32)
    # The first column holds the no-escape page. The remaining columns enumerate the bitmap population.
    proposed=(3*torch.log2(x.double().square().mean(1).sqrt()/scale)).round().clamp(1,16).int()
    gain=torch.exp2(proposed.double()/3)
    plain=errors(x,scale,mode)
    extended=errors((x/gain[:,None]).float(),scale,mode)*gain.float().square()[:,None]
    widths=torch.as_tensor(page.WIDTH,device=x.device,dtype=torch.long)
    def sums(raw):
        profile=torch.stack([raw[:,:1<<b].amin(1) for b in range(10,17)],-1).view(-1,32,7)
        return profile[:,torch.arange(32,device=x.device),widths-10]
    regular=sums(plain)
    benefit=regular-sums(extended)
    order=benefit.argsort(dim=2,descending=True,stable=True)
    mask=order.argsort(2)<torch.arange(33,device=x.device)[None,:,None]
    total=(regular-benefit*mask).sum(2)
    n=total.argmin(1)
    idx=torch.arange(len(pages),device=x.device)
    use=mask[idx,n].flatten()
    bits=widths[n].flatten()
    cost=torch.where(use[:,None],extended,plain)
    cost.masked_fill_(torch.arange(65536,device=x.device)[None,:]>=(1<<bits[:,None]),math.inf)
    values,ids=cost.topk(keep,dim=1,largest=False,sorted=True)
    return ids.short(),(proposed*use).byte(),values[:,0].reshape(-1,32).sum(1)

def select(w,old,scale,mode,keep=128):
    pages=w.float().reshape(-1,32,32)
    if old.shape!=(pages.numel()//32,128):raise ValueError('selector shape')
    # Unmarked pages require 15 bits for the first selector, 16 for every other group.
    ids=old[:,:keep].contiguous().clone()
    first=old[::32]
    valid=first>=0
    selected=first.gather(1,valid.int().argmax(1,keepdim=True))
    ids[::32]=torch.where(valid[:,:keep],first[:,:keep],selected)
    ex=torch.zeros(len(old),device=w.device,dtype=torch.uint8)
    # Inspect any page with a large group, a dominant weight, or an empty 15-bit shortlist.
    flagged=((pages.square().sum(-1).amax(1)>32*(2*scale)**2)|
             (pages.abs().amax((1,2))>7*scale)|(~valid.any(1)))
    targets=flagged.nonzero().flatten()
    if len(targets):
        for tile in targets.split(8):
            sel,extra,_=exact(pages[tile],scale,mode,keep)
            ids.view(-1,32,keep)[tile]=sel.reshape(-1,32,keep)
            ex.view(-1,32)[tile]=extra.reshape(-1,32)
    return ids,ex,len(targets)

def weights(exponents,scale):
    return scale*torch.exp2(exponents.double()/3.)
