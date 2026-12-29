"""Recheck the transfer of Stage A on six large-model projection samples per checkpoint."""
from pathlib import Path
import math,sys,time
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from walshlm import train,codec,fit,selector_index
from walshlm.queue import atomic,read,sha,ident
from walshlm.data import calibration,development
from scripts.round1 import errors

def features(model,data):
    toks=torch.tensor(np.concatenate([a[:,0] for _,a in data]),device='cuda',dtype=torch.long)
    batch=train.batches([len(a) for _,a in data],'cuda')
    core=model.model
    x=core.embed_tokens.to('cuda')(toks)
    core.embed_tokens.cpu()
    rot=core.rotary_emb.to('cuda')
    for i,layer in enumerate(core.layers):
        layer.cuda()
        q=layer.input_layernorm(x)
        v=train.attn(layer,q,rot,batch)
        z=x+layer.self_attn.o_proj(v)
        y=train.mlp(layer,layer.post_attention_layernorm(z))
        x=z+layer.mlp.down_proj(y)
        if i in (0,len(core.layers)//2,len(core.layers)-1):
            yield i,'self_attn.q_proj',q
            yield i,'mlp.down_proj',y
        del q,y,z,v
        layer.cpu()

def choices(reader,name,subset,dim):
    out=[]
    cols=dim//32
    n=0
    for m in reader.done:
        k,offset=m['name'].split('@')
        if k!=name:continue
        if int(offset)!=n or n%cols or m['metrics']['groups']%cols:raise ValueError('tile layout')
        end=n+m['metrics']['groups']
        take=subset[(subset>=n//cols)&(subset<end//cols)]-n//cols
        if len(take):
            a=reader.load(m['index'])[reader.mode]
            out.append(a.view(-1,cols,128)[take])
        n=end
    if sum(map(len,out))!=len(subset):raise ValueError('coverage')
    return torch.cat(out).reshape(-1,128).cuda()

def record(mode,w,weight,a,b,reader,name,subset,tab):
    h=a.float().T@a.float()/len(a)
    dh=b.float().T@b.float()/len(b)
    ids=choices(reader,name,subset,weight.shape[1]) if reader else None
    scale=fit.matrix_scale(weight,mode)
    init=fit.initialize(w,mode,ids,tab,scale)
    target=torch.nn.functional.linear(a,w)
    result=[]
    tests=[('initial',0),('full',126 if mode=='nv' else 128)]
    if mode!='nv':tests.append(('full',32))
    for label,k in tests:
        torch.cuda.synchronize()
        start=time.perf_counter()
        if label=='initial':p=init
        else:
            p,cost=fit.optimize(w,init,None if ids is None else ids[:,:k],a,target,None,
                        torch.ones(len(a),device=a.device),tab)
            if cost[2]>cost[0]*1.00001:raise ValueError('acceptance')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        blob=p.bytes()
        decoded=torch.from_numpy(codec.decode(mode,blob,w.shape)).float().bfloat16().cuda()
        torch.testing.assert_close(decoded,p.weight,rtol=0.,atol=1.e-10)
        result.append(dict(name=name,mode=mode,method=label,choices=k,seconds=elapsed,bytes=len(blob),
                      **errors(w,decoded,h,dh)))
    return result

@torch.inference_mode()
def run(key):
    src=Path('.local/models')/key
    index=read(Path('results')/('selector-index-'+key+'.json'))
    rid=index['id']
    if index['index']!=sha(selector_index.position(rid)):raise ValueError('index')
    source=read(Path('results')/('source-'+key+'.json'))
    if source['sha256']['model.safetensors']!=sha(src/'model.safetensors'):raise ValueError('source')
    data=calibration(key,1729,8192)
    dev=development(key)
    rng=np.random.default_rng(576)
    order=rng.permutation(len(dev))
    sizes=np.cumsum([len(dev[j][1]) for j in order])
    dev=[dev[j] for j in order[:np.searchsorted(sizes,8192)+1]]
    spec=dict(key=key,index=index['index'],shortlist=rid,source=source['revision'],seed=4265,rows=32,
              split=sha(Path('results')/('split-'+key+'.json')),tokens=[sum(len(x) for r,x in d) for d in (data,dev)],
              code={f:sha(f) for f in ('scripts/transfer_screen.py','scripts/round1.py','walshlm/fit.py',
                    'walshlm/selector_index.py','walshlm/train.py','walshlm/codec.py','walshlm/data.py')})
    model=AutoModelForCausalLM.from_pretrained(src,local_files_only=True,torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').eval()
    tab=fit.table('cuda')
    rng=np.random.default_rng(spec['seed'])
    readers={m:selector_index.Reader(rid,m) for m in ('pair','w2','w4')}
    if any(v.cfg['checkpoint']!=key for v in readers.values()):raise ValueError('key')
    records=[]
    # Interleave two teacher streams so at most one transformer block needs to be resident.
    for (i,k,a),(j,l,b) in zip(features(model,data),features(model,dev),strict=True):
        if (i,k)!=(j,l):raise ValueError('feature alignment')
        name=f'model.layers.{i}.{k}.weight'
        weight=model.get_parameter(name)
        subset=np.sort(rng.choice(len(weight),size=spec['rows'],replace=False))
        w=weight[subset]
        for mode in ('nv','pair','w2','w4'):
            path=Path('.local/transfer')/ident(spec)/(name+'-'+mode+'.json')
            if not path.exists():atomic(path,record(mode,w,weight,a,b,readers.get(mode),name,subset,tab))
            rows=read(path)
            print(key,name,mode,[round(x['dev'],7) for x in rows],flush=True)
            records+=rows
    if len(records)!=66:raise ValueError('coverage')
    out=dict(spec=spec,records=records,peak=torch.cuda.max_memory_allocated())
    atomic(Path('results')/('transfer-'+key+'.json'),out)

if __name__=='__main__':
    for key in sys.argv[1:]:run(key)

