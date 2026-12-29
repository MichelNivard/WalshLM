"""Proposal and acceptance rules for calibration experiments beyond the pilot."""
import torch
from torch.nn import functional as F
from . import fit,refine

def radial(y,t,gamma,eps,imp,sink):
    """Normalized post-norm error and a robust error on lengths, split by position."""
    ref=fit.norm(t,gamma,eps).float()
    diff=fit.norm(y,gamma,eps).float()-ref
    angular=(diff.square().mean(1)*imp).sum()/(ref.square().mean(1)*imp).sum().clamp_min(1.e-16)
    lr=.5*((y.float().square().mean(1)+eps).log()-(t.float().square().mean(1)+eps).log())
    loss=F.smooth_l1_loss(lr,torch.zeros_like(lr),beta=.1,reduction='none')
    parts=[]
    for group in (sink,~sink):
        weights=imp*group
        parts.append((loss*weights).sum()/weights.sum().clamp_min(1.e-16))
    return angular+.05*(parts[0]+parts[1]),angular,parts[0],parts[1]

def radial_gradient(x,w,goal,base,imp,gamma,eps,sink):
    # The unmodified post-norm proposal supplies the curvature and the tangential component.
    # Add an approximate preconditioned first derivative of the radial term.
    y=fit.actual(x,w,base).float()
    inv=torch.rsqrt(y.square().mean(1)+eps)
    lr=-inv.log()-.5*(goal.float().square().mean(1)+eps).log()
    reg=(lr/.1).clamp(-1,1)
    weights=sum(imp*part/(imp*part).sum().clamp_min(1.e-16) for part in (sink,~sink))
    return ((y*(.025*weights*inv.square()*reg)[:,None]).T@x.float())

def solve(cfg,w,prior,choices,x,t,b,imp,tab,gamma=None,eps=1.e-5,sink=None):
    mix=cfg['mix'] if b is not None else 0.
    metric='full' if b is not None else cfg['metric']
    direction=cfg.get('direction','nearest')
    radius=cfg.get('radial',False) and b is not None
    if radius and mix!=1.:raise ValueError('radial comparison requires post-norm')
    if metric=='weight':return fit.optimize(w,prior,choices,x,t,b,imp,tab,metric='weight')
    h,g=fit.moments(x,prior.weight,t,b,imp,gamma,eps,mix,cfg['damp'],cfg['shrink'],metric)
    if metric=='diag':g=(prior.weight.float()-w.float())*h.diagonal()
    if radius:g+=radial_gradient(x,prior.weight,t,b,imp,gamma,eps,sink)
    ans=refine.sweep(w,prior,choices,h,g,tab,cfg['passes'],direction='nearest' if direction=='repair' else direction)
    if direction=='repair':
        updated=g+(ans.weight.float()-prior.weight.float())@h
        ans=refine.sweep(w,ans,choices,h,updated,tab,direction='feedback',reverse=True)
    picked,stat=fit.pick_rows(x,prior,ans,t,b,imp,gamma,eps,mix)
    if radius:
        pool=[prior,ans,picked]
        costs=torch.stack([radial(fit.actual(x,p.weight,b),t,gamma,eps,imp,sink)[0] for p in pool])
        idx=int(costs.argmin())
        picked=pool[idx]
        stat=torch.stack([costs[0],costs[1],costs[idx],(picked.weight!=prior.weight).any(1).sum()])
    return picked,stat

def downstream_step(model,block,names,solutions,lookup,forward,goal,importance,tab,gamma,eps,mix):
    """Use gradients through nonlinear operations to propose legal joint updates. No dense residue."""
    parameters=[block.get_submodule(k).weight for k in names]
    def loss(pred):
        imp=importance[:,None]
        raw=((pred.float()-goal.float()).square()*imp).sum()/(goal.float().square()*imp).sum().clamp_min(1.e-15)
        if not mix:return raw
        target=fit.norm(goal,gamma,eps).float()
        post=((fit.norm(pred,gamma,eps).float()-target).square()*imp).sum()/(target.square()*imp).sum().clamp_min(1.e-15)
        return raw*(1-mix)+post*mix
    with torch.enable_grad():
        for p in parameters:p.requires_grad_(True)
        y,x=forward()
        before=loss(y)
        grads=torch.autograd.grad(before,parameters)
        for p in parameters:p.requires_grad_(False)
        x=x.detach().float()
        before=before.detach()
        del y
    h=x.T@(x*importance[:,None])/importance.sum()
    h.diagonal().add_(h.diagonal().mean()*.001)
    trial={}
    for name,p,grad in zip(names,parameters,grads):
        old=solutions[name]
        ref=model.get_submodule(name).weight
        g=grad.float()
        # Fix the gradient norm to the local reconstruction scale. The full nonlinear
        # replay decides whether this surrogate descent actually helped.
        size=((old.weight.float()-ref.float())@h).norm()
        g=g*(size/g.norm().clamp_min(1.e-16))
        opt=refine.sweep(ref,old,lookup[name],h,g,tab,direction='alternate')
        p.copy_(opt.weight)
        trial[name]=opt
    after=loss(forward()[0])
    accept=bool(after<before)
    if accept:solutions.update(trial)
    else:
        for name,p in zip(names,parameters):p.copy_(solutions[name].weight)
    return dict(before=float(before),trial=float(after),accepted=accept)
