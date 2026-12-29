"""Independent post-pilot worker with small restart files and explicit experimental objectives."""
from pathlib import Path
import copy,time,os
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from transformers import AutoModelForCausalLM
from . import fit,refine,codec,train,variants,objectives
from .queue import Run,atomic,read,sha
from .model import export

def layerfit(model,cfg,i,bf,student,batch,importance,tab,search,lookup,sink):
    base=model.model.layers[i]
    new=copy.deepcopy(base)
    rot=model.model.rotary_emb
    eps=model.config.rms_norm_eps
    mode=cfg['mode']
    na=8192*cfg['A']
    nb=8192*cfg['B']
    nonlinear=cfg.get('nonlinear',False)
    if nonlinear and (na!=nb or nb>32768):raise ValueError('use small equal slices for gradient recovery')
    solutions={}
    options={}
    logs={}
    packed={}
    def write(key):
        full=f'model.layers.{i}.{key}.weight'
        ans=solutions[key]
        blob=ans.bytes()
        packed[full]=torch.from_numpy(np.frombuffer(blob,'u1').copy())
        verified=torch.from_numpy(codec.decode(mode,blob,ans.weight.shape)).float().bfloat16()
        torch.testing.assert_close(verified,ans.weight.cpu(),rtol=0.,atol=1.e-10)
        new.get_submodule(key).weight.copy_(verified)
    def solve(key,x,second=None):
        full=f'model.layers.{i}.{key}.weight'
        w=base.get_submodule(key).weight
        start=time.perf_counter()
        choices=None
        if mode=='d4x':
            from .vector_screen import shortlist,rank
            scale=fit.matrix_scale(w,mode)
            choices=rank(w,shortlist(w,scale,tab,cfg['keep']),scale,tab)
        elif mode!='nv':
            candidates=torch.cat([search.load(j)[mode][:,:cfg['keep']].contiguous() for j in lookup[full]])
            choices=candidates.to(w.device)
            del candidates
        old=refine.start(w,mode,choices,tab)
        target=F.linear(x[:na],w)
        ans,costs=objectives.solve(cfg,w,old,choices,x[:na],target,None,importance[:na],tab)
        logs[key+'.A']=costs.tolist()
        del old,target
        if second is not None and nb:
            z,residual,goal,gain=second
            ans,costs=objectives.solve(cfg,w,ans,choices,z[:nb],goal[:nb],residual[:nb],importance[:nb],tab,
                                       gain,eps,sink[:nb])
            logs[key+'.B']=costs.tolist()
        solutions[key]=ans
        if nonlinear:options[key]=choices
        if nonlinear and second is None:new.get_submodule(key).weight.copy_(ans.weight)
        else:write(key)
        logs[key+'.seconds']=time.perf_counter()-start
    def propagate(names,forward,goal,gamma):
        result=objectives.downstream_step(base,new,names,solutions,options,forward,goal,importance,tab,gamma,eps,cfg['mix'])
        for key in names:write(key)
        options.clear()
        return result

    clean=base.input_layernorm(bf)
    clean_o=train.attn(base,clean,rot,batch)
    clean_post=bf+base.self_attn.o_proj(clean_o)
    qkv=['self_attn.'+k+'_proj' for k in ('q','k','v')]
    for key in qkv:solve(key,clean)
    del clean
    z=train.attn(new,new.input_layernorm(student),rot,batch)
    gain=base.post_attention_layernorm.weight
    solve('self_attn.o_proj',clean_o,(z,student,clean_post,gain))
    post=student+new.self_attn.o_proj(z)
    del clean_o,z
    if nonlinear:
        def attention():
            a=new.input_layernorm(student)
            return student+new.self_attn.o_proj(train.attn(new,a,rot,batch)),a
        logs['gradient_attn']=propagate(qkv,attention,clean_post,gain)
        post=attention()[0]
    u=base.post_attention_layernorm(clean_post)
    pair=['mlp.gate_proj','mlp.up_proj']
    for key in pair:solve(key,u)
    clean_down=train.mlp(base,u)
    target=clean_post+base.mlp.down_proj(clean_down)
    del u
    y=train.mlp(new,new.post_attention_layernorm(post))
    gamma=(model.model.layers[i+1].input_layernorm if i+1<len(model.model.layers) else model.model.norm).weight
    solve('mlp.down_proj',clean_down,(y,post,target,gamma))
    student_out=post+new.mlp.down_proj(y)
    del clean_down,y
    if nonlinear:
        def mlp():
            a=new.post_attention_layernorm(post)
            return post+new.mlp.down_proj(train.mlp(new,a)),a
        logs['gradient_mlp']=propagate(pair,mlp,target,gamma)
        student_out=mlp()[0]
    logs['out']=train.local_vectors(student_out,target)
    logs['post']=train.local_vectors(post,clean_post)
    for mask,label in [(sink,'start'),(~sink,'other')]:
        if mask.any():logs[label]=train.local_vectors(student_out[mask],target[mask])
    return target,student_out,packed,logs

@torch.no_grad()
def work(run):
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('device')
    cfg=run.cfg
    tab=fit.table(device)
    model=AutoModelForCausalLM.from_pretrained(cfg['source'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).to(device)
    data=variants.samples(cfg)
    if cfg['weighting'] in ('attention','shuffled'):
        weights=variants.attention_importance(model,data,cfg['weighting']=='shuffled',cfg['seed'],cfg['emphasis'])
    else:weights=train.input_weights(cfg,data)
    importance=torch.tensor(weights,device=device)
    x=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device=device,dtype=torch.long)
    sink=torch.tensor(np.concatenate([np.arange(len(a))<4 for _,a in data]),device=device)
    batch=train.batches([len(a) for _,a in data],device)
    counts=dict(input_tokens=len(x),assistant_tokens=int(sum(a[:,1].sum() for r,a in data)),
                supervised=int((weights>0).sum()),weight_mass=float(weights.sum(dtype='d')))
    teacher=model.model.embed_tokens(x)
    student=teacher
    search=Run(Path('.local/runs')/cfg['shortlist']) if cfg.get('shortlist') else None
    if search:
        search.verify(True)
        assert search.cfg['checkpoint']==cfg['key'] and search.cfg['keep']>=cfg['keep']
    lookup=train.screened(search)
    stop=cfg.get('layers',len(model.model.layers))
    assert 0<stop<=len(model.model.layers)
    cache=run.path/'latest.safetensors'
    info=run.path/'latest.json'
    resume=0
    if run.done and cache.exists() and info.exists():
        meta=read(info)
        if meta['id']==run.path.name and 0<meta['layers']<=len(run.done) and sha(cache)==meta['sha']:
            state=load_file(cache,device='cpu')
            teacher,student=state['teacher'].to(device),state['student'].to(device)
            del state
            resume=meta['layers']
    for j in range(resume,len(run.done)):
        teacher,student=train.replay(model,cfg['mode'],j,teacher,student,batch,run.load(j))
    if run.done:
        assert train.tensor_digest(student)==run.done[-1]['metrics']['student_sha']
        assert train.tensor_digest(teacher)==run.done[-1]['metrics']['teacher_sha']
    for i in range(len(run.done),stop):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        run.current=f'layer-{i}'
        start=time.perf_counter()
        teacher,student,packed,logs=layerfit(model,cfg,i,teacher,student,batch,importance,tab,search,lookup,sink)
        stats=dict(**counts,student_sha=train.tensor_digest(student),teacher_sha=train.tensor_digest(teacher),
                   details=logs,peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
        # Keep all packed units. The last verified activation snapshot plus the later units
        # are sufficient to replay a prefix, which reduces write traffic on large trials.
        if (i+1)%6==0 and i+1<stop:
            temp=cache.with_suffix('.tmp')
            save_file(dict(teacher=teacher.cpu(),student=student.cpu()),str(temp))
            os.replace(temp,cache)
            atomic(info,dict(id=run.path.name,layers=i+1,sha=sha(cache)))
        run.commit(run.current,packed,**stats)
    if stop!=len(model.model.layers):return dict(layers=stop)
    folder=Path('.local/fitted')/cfg['key']/run.path.name
    def fetch(k,w):return run.load(int(k.split('.')[2]))[k].numpy().tobytes()
    if not folder.exists():
        meta=export(cfg['source'],folder,cfg['mode'],fetch,dict(run=run.path.name,config=cfg))
    else:
        meta=read(folder/'walshlm.json')
        assert meta['provenance']['run']==run.path.name
        assert all(sha(folder/f)==h for f,h in meta['sha256'].items())
    cache.unlink(missing_ok=True)
    return dict(layers=stop,projection_bytes=meta['projection_bytes'],file_sha=meta['sha256']['packed.safetensors'])
