"""Independent range-aware fits. Freeze the selected bit allocation before Stage A."""
from pathlib import Path
import copy,time
import torch,numpy as np
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from . import train,codec,variants,guarded,fit,selector_index,ratefit,widestep,pagestep
from .train import attn,mlp,local_vectors
from .streamed import restore,save_activation,serialize,verify_state
from .loader import decode,RANGED

def layerfit(model,cfg,i,bf,student,batch,importance,tab,search,lookup):
    device=bf.device
    base=model.model.layers[i]
    new=copy.deepcopy(base)
    rot=model.model.rotary_emb
    eps=model.config.rms_norm_eps
    mode,kind=cfg['mode'].split('-')
    na=8192*cfg['A']
    nb=8192*cfg['B']
    mix=cfg['mix']
    packed={}
    logs={}
    def solve(key,x,second=None):
        full=f'model.layers.{i}.{key}.weight'
        w=base.get_submodule(key).weight
        start=time.perf_counter()
        candidates=torch.cat([search.load(j)[mode] for j in lookup[full]]).to(device)
        scale=fit.matrix_scale(w,mode)
        if kind=='wide':
            choices,n=widestep.rerank(w,candidates,scale,mode,cfg['keep'])
            extra=None
            stats=dict(groups=len(candidates),rescreened=n)
        elif kind=='page':
            choices,extra,n=pagestep.select(w,candidates,scale,mode,cfg['keep'])
            marks=(extra>0).view(-1,32).sum(1)
            stats=dict(groups=len(candidates),rescanned_pages=n,extended_groups=int(marks.sum()),
                       page_histogram=torch.bincount(marks,minlength=33).tolist())
        else:raise ValueError(kind)
        del candidates
        logs[key+'.range']=stats
        old=ratefit.initialize(w,mode,choices,tab,scale,extra)
        stats['initial_sse']=float((old.weight.float()-w.float()).square().sum())
        target=F.linear(x[:na],w)
        ans,costs=ratefit.optimize(w,old,choices,x[:na],target,None,importance[:na],tab,extra)
        logs[key+'.A']=costs.tolist()
        del old,target
        if second is not None and cfg['B']>0:
            z,residual,goal,gain=second
            ans,costs=ratefit.optimize(w,ans,choices,z[:nb],goal[:nb],residual[:nb],importance[:nb],tab,extra,
                                   gamma=gain,eps=eps,mix=mix)
            logs[key+'.B']=costs.tolist()
        blob=ratefit.pack(ans,extra)
        if extra is None:stats['extended_groups']=int((widestep.exponent(ans.ids)>0).sum())
        if len(blob)!=4+stats['groups']*codec.BLOCK_BYTES[mode]:raise ValueError('payload')
        packed[full]=torch.from_numpy(np.frombuffer(blob,'u1').copy())
        # Replay from serialized bytes to make the student path identical on restart.
        verified=torch.from_numpy(decode(cfg['mode'],blob,w.shape)).float().bfloat16()
        torch.testing.assert_close(verified,ans.weight.cpu(),rtol=0.,atol=1.e-10)
        new.get_submodule(key).weight.copy_(verified)
        logs[key+'.seconds']=time.perf_counter()-start

    clean=base.input_layernorm(bf)
    clean_o=attn(base,clean,rot,batch)
    clean_post=bf+base.self_attn.o_proj(clean_o)
    for k in ['q','k','v']:solve(f'self_attn.{k}_proj',clean)
    del clean
    z=attn(new,new.input_layernorm(student),rot,batch)
    solve('self_attn.o_proj',clean_o,(z,student,clean_post,base.post_attention_layernorm.weight))
    post=student+new.self_attn.o_proj(z)
    del clean_o,z
    u=base.post_attention_layernorm(clean_post)
    for k in ['gate','up']:solve(f'mlp.{k}_proj',u)
    clean_down=mlp(base,u)
    target=clean_post+base.mlp.down_proj(clean_down)
    del u
    y=mlp(new,new.post_attention_layernorm(post))
    gamma=(model.model.layers[i+1].input_layernorm if i+1<len(model.model.layers) else model.model.norm).weight
    solve('mlp.down_proj',clean_down,(y,post,target,gamma))
    student_out=post+new.mlp.down_proj(y)
    del clean_down,y
    logs['out']=local_vectors(student_out,target)
    logs['post']=local_vectors(post,clean_post)
    return target,student_out,packed,logs

def replay(model,mode,i,bf,student,batch,state):
    base=model.model.layers[i]
    new=copy.deepcopy(base)
    for name,p in state.items():
        local=name.split('.',3)[3]
        w=new.get_parameter(local)
        w.copy_(torch.from_numpy(decode(mode,p.numpy().tobytes(),w.shape)).float().bfloat16())
    def forward(layer,x):
        z=attn(layer,layer.input_layernorm(x),model.model.rotary_emb,batch)
        post=x+layer.self_attn.o_proj(z)
        return post+layer.mlp(layer.post_attention_layernorm(post))
    return forward(base,bf),forward(new,student)

@torch.no_grad()
def work(run):
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('device')
    cfg=run.cfg
    mode=cfg['mode']
    if (mode not in RANGED or cfg['direction']!='nearest' or cfg['passes']!=1 or cfg['metric']!='full'
        or cfg['radial'] or cfg['nonlinear'] or cfg['shrink'] or cfg['damp'] or not 1<=cfg['keep']<=128):
        raise ValueError('unsupported research treatment')
    data=guarded.samples(cfg) if cfg.get('filtered') else variants.samples(cfg)
    model=AutoModelForCausalLM.from_pretrained(cfg['source'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    if cfg['weighting'] in ('attention','shuffled'):
        weights=variants.attention_importance(model.to(device),data,cfg['weighting']=='shuffled',cfg['seed'],cfg['emphasis'])
        model.cpu()
    else:weights=train.input_weights(cfg,data)
    importance=torch.tensor(weights,device=device)
    x=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device=device,dtype=torch.long)
    batch=train.batches([len(a) for _,a in data],device)
    counts=dict(input_tokens=len(x),assistant_tokens=int(sum(a[:,1].sum() for r,a in data)),
                supervised=int((weights>0).sum()),weight_mass=float(weights.sum(dtype='d')))
    if len(x)!=8192*max(cfg['A'],cfg['B']):raise ValueError('budget')
    search=selector_index.Reader(cfg['shortlist'],mode.split('-')[0]) if cfg.get('shortlist') else None
    if search is not None and (search.cfg['checkpoint']!=cfg['key'] or search.cfg['keep']<cfg['keep']):
        raise ValueError('selector origin')
    lookup=train.screened(search)
    layers=model.model.layers
    stop=cfg.get('layers',len(layers))
    if not 0<stop<=len(layers):raise ValueError('depth')
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    tab=fit.table(device)
    resume,teacher,student=restore(run,model,x,device)
    restored=len(run.done)
    if resume:verify_state(run,resume-1,student,teacher)
    print('restored',resume,'completed',len(run.done),'input',counts,flush=True)
    for i in range(resume,stop):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        run.current=f'layer-{i}'
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        base=layers[i].to(device)
        if i+1<len(layers):layers[i+1].input_layernorm.to(device)
        if i<len(run.done):
            teacher,student=replay(model,mode,i,teacher,student,batch,run.load(i))
        else:
            teacher,student,packed,logs=layerfit(model,cfg,i,teacher,student,batch,importance,tab,search,lookup)
            stats=dict(**counts,student_sha=train.tensor_digest(student),teacher_sha=train.tensor_digest(teacher),
                      details=logs,peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
            if (i+1)%cfg['snapshot_every']==0 and i+1<stop:save_activation(run,i+1,teacher,student)
            run.commit(run.current,packed,**stats)
        base.cpu()
        if i+1==restored:
            verify_state(run,i,student,teacher)
    return serialize(run,model,stop)
