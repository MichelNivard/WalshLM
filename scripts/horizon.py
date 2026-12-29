"""Round two screens. Modify one quantized layer and replay the next two untouched student layers."""
from pathlib import Path
import numpy as np
import torch,time,sys,gc
from transformers import AutoModelForCausalLM
from walshlm import train,adaptive,variants,fit,data,model
from walshlm.selector_index import Reader
from walshlm.queue import atomic,ident,read,sha

def treatments(chat):
    yield 'raw',dict(mix=0.)
    yield 'post',dict(mix=1.)
    yield 'radial',dict(mix=1.,radial=True)
    yield 'gradient',dict(mix=1.,nonlinear=True)
    if chat:
        for weight in ('hybrid','attention','shuffled'):yield weight,dict(mix=0.,weight=weight)

def forward(m,i,x,batch):
    layer=m.model.layers[i]
    z=train.attn(layer,layer.input_layernorm(x),m.model.rotary_emb,batch)
    post=x+layer.self_attn.o_proj(z)
    return post+layer.mlp(layer.post_attention_layernorm(post))

def measure(m,i,y,t,sink):
    result=train.local_vectors(y,t)
    n=len(m.model.layers)
    norm=m.model.norm if i+1==n else m.model.layers[i+1].input_layernorm
    yp,tp=norm(y),norm(t)
    result['post_relative']=float((yp.float()-tp.float()).norm()/tp.float().norm())
    for k,mask in [('start',sink),('rest',~sink)]:
        result[k]=train.local_vectors(y[mask],t[mask])
    if i+1==n:
        a=m.lm_head(tp[::128]).float().log_softmax(-1)
        b=m.lm_head(yp[::128]).float().log_softmax(-1)
        result['kl']=float((a.exp()*(a-b)).sum(-1).mean())
    return result

def panel(m,ds):
    tokens=torch.tensor(np.concatenate([v[:,0] for _,v in ds]),device='cuda',dtype=torch.long)
    sink=torch.tensor(np.concatenate([np.arange(len(v))<4 for _,v in ds]),device='cuda')
    groups=train.batches([len(v) for _,v in ds],'cuda')
    x=m.model.embed_tokens(tokens)
    return [x,x,groups,sink]

@torch.no_grad()
def screen(key):
    src=Path('.local/models')/key
    chat=key.endswith('Instruct')
    if '135M' not in key:raise ValueError('small screen only')
    clean=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
           attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False).cuda()
    depth=len(clean.model.layers)
    tab=fit.table('cuda')
    cal=data.calibration(key,1729,8192)
    raw=data.development(key)
    dev=variants.take((raw[j] for j in np.random.default_rng(576).permutation(len(raw))),8192)
    weights={}
    for rule in (['uniform','attention','shuffled','hybrid'] if chat else ['uniform']):
        w=variants.attention_importance(clean,cal,rule=='shuffled',1729) if rule in ('attention','shuffled') else train.input_weights(dict(weighting=rule),cal)
        weights[rule]=torch.as_tensor(w,device='cuda')
    records=[]
    spec=dict(key=key,inputs={k:ident([r['origin'] for r,v in ds]) for k,ds in [('cal',cal),('dev',dev)]},
              source=sha(src/'model.safetensors'),code={p:sha(p) for p in ['scripts/horizon.py','walshlm/adaptive.py',
                'walshlm/fit.py','walshlm/refine.py','walshlm/train.py','walshlm/variants.py','walshlm/objectives.py',
                'walshlm/selector_index.py','walshlm/model.py','walshlm/codec.py']})
    for j,mode in enumerate(('nv','w2','pair','w4')):
        experiment=read(Path('.local/grid')/key/'cross'/f'cross-{j+4:02}.json')
        artifact=Path('.local/fitted')/key/experiment['id']
        meta=read(artifact/'walshlm.json')
        cfg=meta['provenance']['config']
        if cfg['mode']!=mode or cfg['key']!=key or cfg['A']!=1 or cfg['B']!=1 or cfg['mix']!=1:raise ValueError('wrong prefix')
        prefix=model.load(artifact,'decoded','cuda').requires_grad_(False)
        search=Reader(cfg['shortlist'],mode) if mode!='nv' else None
        index=train.screened(search)
        states=[panel(clean,ds) for ds in (cal,dev)]
        root=Path('.local/horizon')/key/ident(dict(**spec,prefix=meta['sha256']['packed.safetensors']))
        for i in range(depth):
            if i in (0,depth//2,depth-1):
                for label,options in treatments(chat):
                    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                    file=root/f'{i}-{label}.json'
                    if file.exists():
                        records.append(read(file))
                        continue
                    args=dict(options)
                    rule=args.pop('weight','uniform')
                    trial=dict(cfg,**args,weighting=rule)
                    train_x,train_y,groups,sink=states[0]
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    t,y,state,log=adaptive.layerfit(clean,trial,i,train_x,train_y,groups,weights[rule],tab,search,index,sink)
                    torch.cuda.synchronize()
                    fit_seconds=time.perf_counter()-start
                    results={}
                    for part,(tx,sy,batch,mask) in zip(('cal','dev'),states,strict=True):
                        target,out=train.replay(clean,mode,i,tx,sy,batch,state)
                        if part=='cal' and (not torch.equal(target,t) or not torch.equal(out,y)):
                            raise ValueError('calibration replay mismatch')
                        steps=[measure(clean,i,out,target,mask)]
                        for k in range(i+1,min(i+3,depth)):
                            target,out=forward(clean,k,target,batch),forward(prefix,k,out,batch)
                            steps.append(measure(clean,k,out,target,mask))
                        results[part]=steps
                    row=dict(layer=i,mode=mode,method=label,prefix=experiment['id'],fit_seconds=fit_seconds,
                        seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated(),results=results,
                        training={k:v for k,v in log.items() if k.startswith('gradient_')})
                    atomic(file,row)
                    records.append(row)
                    print(key,mode,i,label,round(results['dev'][-1]['post_relative'],5),round(fit_seconds,2),flush=True)
            for s in states:
                s[0]=forward(clean,i,s[0],s[2])
                s[1]=forward(prefix,i,s[1],s[2])
        del prefix,states
        gc.collect()
        torch.cuda.empty_cache()
    atomic(Path('results')/('horizon-'+key+'.json'),dict(spec=spec,rows=records))

if __name__=='__main__':
    for key in sys.argv[1:]:screen(key)

