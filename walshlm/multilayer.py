"""Calibration-only discrete gradient recovery with a frozen downstream suffix."""
from pathlib import Path
import math,struct,time
import torch
import numpy as np
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from safetensors import safe_open
from . import fit,train,codec,data,model,streamed,selector_index
from .queue import read,sha,atomic

OUTPUTS=('self_attn.o_proj','mlp.down_proj')

def unpack(mode,blob,weight):
    n,d=weight.shape
    scale=struct.unpack_from('<f',blob)[0]
    raw=np.frombuffer(blob,'u1',offset=4).reshape(-1,codec.BLOCK_BYTES[mode])
    width=1 if mode=='nv' else 2
    ids=raw[:,:width].copy().view('<u'+str(width)).reshape(n,-1)
    bits={'nv':4,'w4':4,'pair':5,'w2':2}[mode]
    codes=codec.unpack_bits(raw[:,width:],bits).astype('u1').reshape(n,ids.shape[1],-1)
    p=fit.Proposal(weight.detach().clone(),torch.as_tensor(ids.astype('i'),device=weight.device),
                   torch.as_tensor(codes,device=weight.device),scale,mode)
    if p.bytes()!=blob:raise ValueError('proposal round trip')
    return p

def block(m,i,x,groups,features=None):
    layer=m.model.layers[i]
    z=train.attn(layer,layer.input_layernorm(x),m.model.rotary_emb,groups)
    post=x+layer.self_attn.o_proj(z)
    v=train.mlp(layer,layer.post_attention_layernorm(post))
    if features is not None:
        features.extend([z.detach(),v.detach(),post.detach()])
    return post+layer.mlp.down_proj(v)

class Teacher:
    @torch.no_grad()
    def __init__(self,m,examples):
        self.model=m
        self.n=len(m.model.layers)
        self.tokens=torch.tensor(np.concatenate([v[:,0] for _,v in examples]),device='cuda',dtype=torch.long)
        self.batch=train.batches([len(v) for _,v in examples],'cuda')
        self.states=[m.model.embed_tokens(self.tokens)]
        for i in range(self.n):
            self.states.append(block(m,i,self.states[-1],self.batch))
        self.terminal=m.lm_head(m.model.norm(self.states[-1][::32])).float().log_softmax(-1)
        self.counts=dict(input_tokens=len(self.tokens),assistant_tokens=int(sum(x[:,1].sum() for r,x in examples)),
                    supervised=len(self.tokens),weight_mass=float(len(self.tokens)))

def objective(m,reference,i,student,window,kl,features=None):
    end=min(i+window,reference.n)
    if end<=i:raise ValueError('window')
    y=student
    for j in range(i,end):
        y=block(m,j,y,reference.batch,features if j==i else None)
    norm=m.model.norm if end==reference.n else m.model.layers[end].input_layernorm
    target=norm(reference.states[end]).float()
    error=(norm(y).float()-target).square().sum()/target.square().sum().clamp_min(1.e-16)
    divergence=error.new_zeros(())
    if kl:
        for j in range(end,reference.n):
            def onward(inp,layer=j):return block(m,layer,inp,reference.batch)
            if torch.is_grad_enabled():
                y=checkpoint(onward,y,use_reentrant=False,preserve_rng_state=False)
            else:y=onward(y)
        ll=m.lm_head(m.model.norm(y[::32])).float().log_softmax(-1)
        t=reference.terminal
        divergence=(t.exp()*(t-ll)).sum(-1).mean()
    return error+kl*divergence,torch.stack([error.detach(),divergence.detach()])

def payload(seed,i):
    prefix=f'model.layers.{i}.'
    vals={k:seed.get_tensor(k).clone() for k in seed.keys() if k.startswith(prefix) and k.endswith('_proj.weight')}
    if len(vals)!=7:raise ValueError('incomplete seed')
    return vals

def restore(student,parts,mode):
    for k,t in parts.items():
        w=student.get_parameter(k)
        arr=codec.decode(mode,t.numpy().tobytes(),w.shape)
        w.copy_(torch.from_numpy(arr).float().bfloat16())

@torch.no_grad()
def step(m,teacher,stream,i,cfg,parts,table,search,index):
    mode=cfg['mode']
    kw=dict(window=cfg['window'],kl=cfg['kl'])
    keys=[f'model.layers.{i}.{name}.weight' for name in OUTPUTS]
    params=[m.get_parameter(k) for k in keys]
    features=[]
    with torch.enable_grad():
        for p in params:p.requires_grad_(True)
        try:
            loss,initial=objective(m,teacher,i,stream,**kw,features=features)
            grads=torch.autograd.grad(loss,params)
            before=loss.detach()
            del loss
        finally:
            for p in params:p.requires_grad_(False)
    proposal={}
    changes=[]
    for k,p,g,x in zip(keys,params,grads,features[:2],strict=True):
        target=teacher.model.get_parameter(k)
        old=unpack(mode,parts[k].numpy().tobytes(),p)
        h=x.float().T@x.float()/len(x)
        h.diagonal().add_(h.diagonal().mean()*.001)
        local=(old.weight.float()-target.float())@h
        grad=g.float()
        grad.mul_(.5*local.norm()/grad.norm().clamp_min(1.e-20))
        ids=None if mode=='nv' else torch.cat([search.load(j)[mode] for j in index[k]]).to(p.device)
        update=fit.sweep(target,old,ids,h,grad,table)
        changes.append(int((old.ids!=update.ids).sum()))
        blob=update.bytes()
        proposal[k]=torch.from_numpy(np.frombuffer(blob,'u1').copy())
        check=torch.from_numpy(codec.decode(mode,blob,p.shape)).float().bfloat16()
        torch.testing.assert_close(check,update.weight.cpu(),rtol=0.,atol=1.e-10)
        p.copy_(check)
        del ids,local,grad,h,update,old
    del grads,features
    after,trial=objective(m,teacher,i,stream,**kw)
    if not torch.isfinite(before+after):raise ValueError('loss')
    accept=bool(after<before)
    if accept:parts.update(proposal)
    else:restore(m,{k:parts[k] for k in keys},mode)
    return dict(accepted=accept,before=float(before),trial=float(after),before_terms=initial.tolist(),
                trial_terms=trial.tolist(),proposed_changes=changes)

def load_teacher(cfg):
    return AutoModelForCausalLM.from_pretrained(cfg['source'],torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False).cuda()

def load_student(cfg):
    mode=cfg['mode']
    prefix=Path('.local/fitted')/cfg['key']/cfg['precursor']
    meta=read(prefix/'walshlm.json')
    old=meta['provenance']['config']
    if (meta['provenance']['run']!=cfg['precursor'] or
        any(old[k]!=cfg[k] for k in ['mode','key','seed','mix','A','B','keep','weighting','metric',
             'passes','damp','shrink','prose','emphasis','revision']) or
        old.get('radial') or old.get('nonlinear') or old.get('direction','nearest')!='nearest' or
        old.get('variant','default')!='default' or old.get('window')):raise ValueError('precursor')
    m=model.load(prefix,'decoded','cuda').requires_grad_(False)
    search=None if mode=='nv' else selector_index.Reader(cfg['shortlist'],mode)
    return prefix,m,search,train.screened(search)

@torch.no_grad()
def work(run):
    cfg=run.cfg
    if (cfg['A'],cfg['B'],cfg['weighting'],cfg['mix'])!=(1,1,'uniform',1.):raise ValueError('pilot')
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1100'):raise ValueError('device')
    clean=load_teacher(cfg)
    teacher=Teacher(clean,data.calibration(cfg['key'],cfg['seed'],8192))
    prefix,m,search,index=load_student(cfg)
    tab=fit.table('cuda')
    student=teacher.states[0]
    n=cfg.get('layers',teacher.n)
    if not 0<n<=teacher.n:raise ValueError('depth')
    with safe_open(prefix/'packed.safetensors',framework='pt',device='cpu') as seed:
        for i in range(n):
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            run.current=f'layer-{i}'
            if i<len(run.done):
                restore(m,run.load(i),cfg['mode'])
                student=block(m,i,student,teacher.batch)
                streamed.verify_state(run,i,student,teacher.states[i+1])
                continue
            start=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            parts=payload(seed,i)
            trial=step(m,teacher,student,i,cfg,parts,tab,search,index)
            outputs=[]
            student=block(m,i,student,teacher.batch,outputs)
            other=[]
            block(clean,i,teacher.states[i],teacher.batch,other)
            logs=dict(out=train.local_vectors(student,teacher.states[i+1]),
                      post=train.local_vectors(outputs[-1],other[-1]),recovery=trial)
            del outputs,other
            run.commit(run.current,parts,**teacher.counts,student_sha=train.tensor_digest(student),
                     teacher_sha=train.tensor_digest(teacher.states[i+1]),details=logs,
                     peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
    return streamed.serialize(run,clean,n)

