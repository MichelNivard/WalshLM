"""Sequential, differential calibration of the seven projections in a Llama block."""
from pathlib import Path
import copy,hashlib,time,json,os
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file,load_file
from . import fit,codec
from .queue import Run,atomic,read,sha
from .data import calibration
from .chat import Dialogue
from .model import export

def batches(lengths,device):
    offsets=np.cumsum([0]+lengths)
    order=sorted(range(len(lengths)),key=lengths.__getitem__)
    batches=[]
    while order:
        index=[order.pop()]
        n=lengths[index[0]]
        while order and (len(index)+1)*n<=4096: index.append(order.pop())
        sizes=np.array([lengths[j] for j in index])
        mask=np.arange(n)[None,:]<sizes[:,None]
        ids=offsets[index,None]+np.arange(n)[None,:]
        ix=torch.tensor(np.where(mask,ids,0),device=device)
        live=torch.tensor(np.flatnonzero(mask),device=device)
        dest=torch.tensor(ids[mask],device=device)
        batches.append((ix,live,dest))
    return batches

def attn(layer,x,rotary,groups):
    """Right padding is invisible to earlier queries under causal SDPA."""
    buf=torch.empty_like(x)
    captured=[]
    hook=layer.self_attn.o_proj.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    try:
        for index,valid,dest in groups:
            a=x[index]
            pos=torch.arange(a.shape[1],device=a.device)[None,:]
            emb=rotary(a,pos)
            layer.self_attn(hidden_states=a,attention_mask=None,position_ids=pos,position_embeddings=emb,
                            past_key_value=None,use_cache=False)
            values=captured.pop().reshape(-1,x.shape[-1])
            buf.index_copy_(0,dest,values.index_select(0,valid))
    finally: hook.remove()
    return buf

def mlp(layer,x):
    return layer.mlp.act_fn(layer.mlp.gate_proj(x))*layer.mlp.up_proj(x)

def input_weights(cfg,data):
    if cfg['weighting']=='uniform': return np.ones(sum(len(x) for r,x in data),'f')
    return np.concatenate([Dialogue(*[x[:,i] if not i else x[:,i].astype(bool) for i in range(4)]).weights(
        cfg['weighting'],cfg.get('emphasis',False)) for r,x in data])

def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

def local_vectors(x,goal):
    s=x.float()
    t=goal.float()
    return dict(relative=float((s-t).norm()/t.norm()),cosine=float(F.cosine_similarity(s,t,dim=1).mean()),
                length_ratio=float(s.norm()/t.norm()))

def screened(r):
    if r is None:return {}
    index={}
    for m in r.done:
        name,offset=m['name'].split('@')
        index.setdefault(name,[]).append(m['index'])
    return index

def layerfit(model,cfg,i,bf,student,batch,importance,tab,search,lookup):
    device=bf.device
    base=model.model.layers[i]
    new=copy.deepcopy(base)
    rot=model.model.rotary_emb
    eps=model.config.rms_norm_eps
    mode=cfg['mode']
    na=8192*cfg['A']
    nb=8192*cfg['B']
    mix=cfg['mix']
    packed={}
    logs={}
    opts={k:cfg[k] for k in ('passes','metric','damp','shrink')}
    def solve(key,x,second=None):
        full=f'model.layers.{i}.{key}.weight'
        w=base.get_submodule(key).weight
        choices=None
        if mode!='nv':
            candidates=torch.cat([search.load(j)[mode] for j in lookup[full]])
            choices=candidates[:,:cfg['keep']].contiguous().to(device)
        old=fit.initialize(w,mode,choices,tab)
        target=F.linear(x[:na],w)
        start=time.perf_counter()
        ans,costs=fit.optimize(w,old,choices,x[:na],target,None,importance[:na],tab,**opts)
        logs[key+'.A']=costs.tolist()
        del old,target
        if second is not None and cfg['B']>0:
            z,residual,goal,gain=second
            ans,costs=fit.optimize(w,ans,choices,z[:nb],goal[:nb],residual[:nb],importance[:nb],tab,
                                   gamma=gain,eps=eps,mix=mix,**dict(opts,metric='full'))
            logs[key+'.B']=costs.tolist()
        blob=ans.bytes()
        packed[full]=torch.from_numpy(np.frombuffer(blob,'u1').copy())
        # Replay from serialized bytes to make the student path identical on restart.
        verified=torch.from_numpy(codec.decode(mode,blob,w.shape)).float().bfloat16()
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
        w.copy_(torch.from_numpy(codec.decode(mode,p.numpy().tobytes(),w.shape)).float().bfloat16())
    def forward(layer,x):
        z=attn(layer,layer.input_layernorm(x),model.model.rotary_emb,batch)
        post=x+layer.self_attn.o_proj(z)
        return post+layer.mlp(layer.post_attention_layernorm(post))
    return forward(base,bf),forward(new,student)

@torch.inference_mode()
def work(run):
    cfg=run.cfg
    device='cuda:0'
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('unexpected worker device')
    tab=fit.table(device)
    model=AutoModelForCausalLM.from_pretrained(cfg['source'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to(device)
    data=calibration(cfg['key'],cfg['seed'],8192*max(cfg['A'],cfg['B']),cfg.get('prose',False))
    weight=torch.as_tensor(input_weights(cfg,data),device=device)
    x=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device=device,dtype=torch.long)
    batch=batches([len(a) for _,a in data],device)
    bf=model.model.embed_tokens(x)
    student=bf
    search=Run(Path('.local/runs')/cfg['shortlist']) if cfg.get('shortlist') else None
    if search:
        search.verify(True)
        assert search.cfg['checkpoint']==cfg['key'] and search.cfg['keep']>=cfg['keep']
    lookup=screened(search)
    stop=cfg.get('layers',len(model.model.layers))
    assert stop<=len(model.model.layers)
    cache=run.path/'latest.safetensors'
    info=run.path/'latest.json'
    if run.done:
        ok=False
        if cache.exists() and info.exists():
            meta=read(info)
            ok=meta['id']==run.path.name and meta['layers']==len(run.done) and sha(cache)==meta['sha']
        if ok:
            state=load_file(cache,device='cpu')
            bf,student=state['teacher'].to(device),state['student'].to(device)
        else:
            for j in range(len(run.done)):
                bf,student=replay(model,cfg['mode'],j,bf,student,batch,run.load(j))
        assert tensor_digest(student)==run.done[-1]['metrics']['student_sha']
        assert tensor_digest(bf)==run.done[-1]['metrics']['teacher_sha']
    for i in range(len(run.done),stop):
        run.current=f'layer-{i}'
        start=time.perf_counter()
        bf,student,packed,logs=layerfit(model,cfg,i,bf,student,batch,weight,tab,search,lookup)
        stats=dict(input_tokens=len(x),assistant_tokens=int(sum(a[:,1].sum() for r,a in data)),
                   student_sha=tensor_digest(student),teacher_sha=tensor_digest(bf),
                   details=logs,peak=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
        temp=cache.with_suffix('.tmp')
        save_file(dict(teacher=bf.cpu(),student=student.cpu()),str(temp))
        os.replace(temp,cache)
        atomic(info,dict(id=run.path.name,layers=i+1,sha=sha(cache)))
        run.commit(run.current,packed,**stats)
    if len(run.done)!=stop:raise ValueError('checkpoint depth')
    if stop==len(model.model.layers):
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
    return dict(layers=stop)
