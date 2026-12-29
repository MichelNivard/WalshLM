"""Intervene on one tensor at a time around the uniform pair model. Validate the joint allocation."""
from collections import Counter
import contextlib,sys,time,os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM,AutoTokenizer
from walshlm import allocation as a,dev,model,codec
from walshlm.queue import sha,read,atomic,ident
from walshlm.data import development
from walshlm.metrics import summarize,paired

def subset(data,chat):
    rng=np.random.default_rng(10817)
    if chat:return sorted(map(int,rng.choice(len(data),10,replace=False)))
    indices=[]
    for src in sorted({r['source'] for r,x in data}):
        rows=[i for i,(r,x) in enumerate(data) if r['source']==src]
        indices.extend(map(int,rng.choice(rows,2,replace=False)))
    return sorted(indices)

def score(m,batches,chat):
    losses=[]
    for x,valid in batches:
        h=m.model(input_ids=x[:,:,0],attention_mask=valid,use_cache=False).last_hidden_state
        active=(x[:,1:,1] if chat else valid[:,1:]).bool()
        hidden=h[:,:-1][active]
        ids=x[:,1:,0][active]
        for j in range(0,len(ids),512):
            ll=m.lm_head(hidden[j:j+512]).float().log_softmax(-1)
            losses.append(-ll.gather(1,ids[j:j+512,None]).flatten())
    return float(torch.cat(losses).double().mean())

def check_source(key,mode):
    j=4+('nv','w2','pair','w4').index(mode)
    row=read(Path('.local/grid')/key/'cross'/f'cross-{j:02}.json')
    p=Path('.local/fitted')/key/row['id']
    cfg=read(p/'walshlm.json')['provenance']['config']
    if (cfg['mode'],cfg['key'],cfg['mix'],cfg['A'],cfg['B'],cfg['seed'])!=(mode,key,1.,1,1,1729):
        raise ValueError('wrong source')
    return p

def sensitivity(m,refs,batches,chat,names,root):
    base=score(m,batches,chat)
    losses={}
    for j,k in enumerate(names):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        dest=root/(k+'.json')
        if not dest.exists():
            p=m.get_parameter(k)
            original=p.clone()
            start=time.monotonic()
            loss={'pair':0.}
            try:
                for mode in ('w2','w4'):
                    p.copy_(refs[mode].get_parameter(k))
                    loss[mode]=score(m,batches,chat)-base
            finally:p.copy_(original)
            atomic(dest,dict(name=k,loss=loss,baseline=base,seconds=time.monotonic()-start))
        state=read(dest)
        if state['name']!=k or state['baseline']!=base:raise ValueError('changed objective')
        losses[k]=state['loss']
        if j%15==0:print(j,len(names),base,flush=True)
    return base,losses

def measure(m,teacher,ds,chat,tok):
    rows=dev.measure(m,teacher,ds,chat,'cuda')
    g=dev.generated(m,tok,'cuda') if chat else []
    scores={name:float(np.mean([r['success'] for r in g if r['family']==name])) for name in sorted({r['family'] for r in g})}
    return dict(total=summarize([r['stats'] for r in rows]),generated_scores=scores,generation=g,items=rows)

@torch.inference_mode()
def run(key):
    if '135M' not in key:raise ValueError('ablation only')
    chat=key.endswith('Instruct')
    src=Path('.local/models')/key
    data=development(key)
    idx=subset(data,chat)
    valid=[data[j] for j in idx]
    ds=[r for j,r in enumerate(data) if j not in idx]
    batches=[dev.batchify(valid,b,'cuda') for b in dev.grouped(valid)]
    roots={mode:check_source(key,mode) for mode in a.MODES}
    teacher=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                  local_files_only=True).cuda().eval()
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    refs={mode:model.load(p,'decoded','cuda') for mode,p in roots.items()}
    active=refs['pair']
    config=read(Path('results')/('source-'+key+'.json'))
    names=sorted(k for k in active.state_dict() if k.endswith('_proj.weight'))
    if len(names)!=config['projections']:raise ValueError('tensor coverage')
    shapes={k:list(active.get_parameter(k).shape) for k in names}
    meta={mode:read(p/'walshlm.json') for mode,p in roots.items()}
    costs={k:{mode:v['projections'][k]['bytes'] for mode,v in meta.items()} for k in names}
    capacity=config['budget_bytes'][1]
    if sum(c['pair'] for c in costs.values())!=capacity:raise ValueError('budget')
    spec=dict(key=key,index=idx,selection_ids=[r['origin'] for r,x in valid],capacity=capacity,source=config['revision'],
      precursors={m:v['sha256']['packed.safetensors'] for m,v in meta.items()},data=sha(Path('results')/('split-'+key+'.json')),
      code={f:sha(f) for f in ('scripts/allocate.py','walshlm/allocation.py','walshlm/model.py',
             'walshlm/codec.py','walshlm/dev.py','walshlm/metrics.py')})
    root=Path('.local/allocate')/key/ident(spec)
    baseline,losses=sensitivity(active,refs,batches,chat,names,root)
    picks,total,gain=a.optimize(costs,losses,capacity)
    payload=root/'projection.bin'
    with contextlib.ExitStack() as stack:
        fields={m:stack.enter_context(safe_open(p/'packed.safetensors',framework='pt',device='cpu')) for m,p in roots.items()}
        def get(k,m):return fields[m].get_tensor(k).numpy().tobytes()
        size=a.write(payload,picks,get)
        if size!=total or size>capacity:raise ValueError('packed size')
        out={'pair':measure(active,teacher,ds,chat,tok)}
        for name,mode,blob in a.parse(payload,shapes):
            if picks[name]!=mode or get(name,mode)!=blob:raise ValueError('round trip')
            w=torch.from_numpy(codec.decode(mode,blob,shapes[name])).float().bfloat16()
            if not torch.equal(w,refs[mode].get_parameter(name).cpu()):raise ValueError('decoded values')
            active.get_parameter(name).copy_(w)
    actual=score(active,batches,chat)
    out['mixed']=measure(active,teacher,ds,chat,tok)
    for name,p in [('bf16',None),('original',Path('.local/initial')/key/'nv'),('matched',check_source(key,'nv'))]:
        eng=model.load(p,'decoded','cuda') if p else teacher
        out[name]=measure(eng,teacher,ds,chat,tok)
        del eng
    def rows(m):return [r['stats'] for r in out[m]['items']]
    paired_vs={k:paired(rows('mixed'),rows(k),[r['source'] for r,x in ds]) for k in out if k!='mixed'}
    seconds=sum(read(root/(k+'.json'))['seconds'] for k in names)
    counts=Counter(picks.values())
    weights=Counter()
    for k,m in picks.items():weights[m]+=int(np.prod(shapes[k]))
    atomic(Path('results')/('allocation-'+key+'.json'),dict(spec=spec,distribution=counts,weights=weights,
           payload=size,tag_bytes=len(names),sha256=sha(payload),projection_bits=size*8/sum(weights.values()),
           intervention_seconds=seconds,selection_nll=dict(pair=baseline,predicted=baseline+gain,actual=actual),
           matrix_loss=losses,bytes_by_matrix=costs,picks=picks,paired=paired_vs,development_holdout=out))
    print(key,dict(counts),total,{k:r['total'] for k,r in out.items()},flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)

