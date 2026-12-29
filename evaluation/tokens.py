"""Checkpointed next-token comparisons. The full suite requires a committed four-board freeze."""
from pathlib import Path
import sys,hashlib,time,math,os,contextlib,gc,json
from collections import defaultdict,Counter
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from transformers import AutoModelForCausalLM,AutoTokenizer
from walshlm.queue import atomic,read,sha,ident,canon
from walshlm.metrics import summarize,paired
from walshlm.dev import grouped,batchify
from walshlm import data,loader as model
from .freeze import gate,KEYS

def wiki(key):
    from walshlm.split import rows,file
    text='\n\n'.join(v['text'] for v in rows(file('Salesforce/wikitext','wikitext-2-raw-v1/test*.parquet')))
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    ids=np.asarray(tok.encode(text,add_special_tokens=False,verbose=False),dtype='<i8')
    if hashlib.sha256(ids.tobytes()).hexdigest()!='4b7e8b6bad59aacd1211867aec8960aa46bd307b2e9cf02b5bca830dcde4df52':
        raise ValueError('continuity tokenization')
    # Non-overlapping windows, including the final partial window. No label crosses a window.
    for i in range(0,len(ids)-1,1024):
        a=np.zeros((len(ids[i:i+1024]),4),'i')
        a[:,0]=ids[i:i+1024]
        yield dict(origin=ident(['wiki2',i]),source='wiki2'),a

def panel(key,name):
    if name=='continuity' and not key.endswith('Instruct'):return list(wiki(key))
    chat=key.endswith('Instruct')
    if name=='prose' and chat:
        key=key.removesuffix('-Instruct')
        gate(key,'bf16')
        chat=False
    elif name!='main':raise ValueError(name)
    sources=(('smol-smoltalk' if '135M' in key else 'smoltalk','ultrachat_200k') if chat else ('c4','github'))
    records=[]
    for src in sources:
        for r,v in data.split(key,'test-'+src+'-104729',locked=True):
            records.append((dict(r,domain=src),v))
    if len(set(r['origin'] for r,v in records))!=len(records):raise ValueError('group duplicate')
    return records

def inputs_digest(records):
    h=hashlib.sha256()
    for r,x in records:
        h.update(canon(r))
        h.update(x.astype('<i4',copy=False).tobytes())
    return h.hexdigest()

def compress(scores,mask):
    return scores[mask].sum(0,dtype=torch.float64).cpu().tolist()

@torch.inference_mode()
def measure(a,logits,teacher,chat,offset):
    n=len(a)-1
    if n<1 or logits.shape!=(n,49152):raise ValueError('logit dimensions')
    device=logits.device
    x=torch.as_tensor(a[1:],device=device,dtype=torch.long)
    truth=x[:,0]
    primary=x[:,1].bool() if chat else torch.ones_like(truth,dtype=torch.bool)
    starts=x[:,2].bool()
    ends=x[:,3].bool()
    ix=torch.nonzero(primary).flatten()
    sample=ix[(-offset)%128::128]
    logp=logits.float().log_softmax(-1)
    nll=-logp.gather(1,truth[:,None]).flatten()
    pred=logits.argmax(-1)
    if teacher is None:
        top2=logits.float().topk(2,-1).values
        teacher=dict(pred=pred.int(),margin=top2[:,0]-top2[:,1],
                     entropy=-(logp.exp()*logp).sum(-1),positions=sample,scores=logp[sample].clone())
    ref=teacher['pred'].long()
    if not torch.equal(sample,teacher['positions']):raise ValueError('teacher mask')
    kl=(teacher['scores'].exp()*(teacher['scores']-logp[sample])).sum(-1)
    match=pred==ref
    scores=torch.stack((torch.ones_like(nll),nll,match,pred==truth),1)
    idx=torch.arange(n,device=device)
    masks={'primary':primary,'teacher_right':primary&(ref==truth),'teacher_wrong':primary&(ref!=truth),
        'full':idx>=0,'first':starts,'end':ends,'positions_1_4':primary&(idx<4),
        'positions_5_128':primary&(idx>=4)&(idx<128),'positions_129_512':primary&(idx>=128)&(idx<512),
        'positions_513_2048':primary&(idx>=512)&(idx<2048),'positions_2049_plus':primary&(idx>=2048)}
    for key,edges in [('margin',[.05,.1,.25,.5,1.]),('entropy',[.25,1.,2.,4.])]:
        z=teacher[key]
        for lo,hi in zip([-math.inf,*edges],edges+[math.inf]):
            masks[f'{key}_{hi}']=primary&(z>lo)&(z<=hi)
    totals=(torch.stack(list(masks.values()))[:,:,None]*scores[None,:,:]).sum(1,dtype=torch.float64).cpu().numpy()
    if not np.isfinite(totals).all():raise ValueError('nonfinite loss')
    values=dict(zip(masks,totals.tolist()))
    if values['primary'][0]!=len(ix):raise ValueError('count')
    diagnostics=dict(kl_sum=float(kl.sum(dtype=torch.float64)),sampled=len(kl),
        high_margin_flips=int(((~match)&primary&(teacher['margin']>.5)).sum()))
    return values,diagnostics,teacher

def aggregate(rows):
    by=defaultdict(list)
    for r in rows:
        for field,values in r['metrics'].items():
            if values[0]:by[field].append(values)
        by['domain/'+r['domain']].append(r['metrics']['primary'])
        by['source/'+r['source']].append(r['metrics']['primary'])
        if r['domain'] in ('c4','github'):by['context/'+str(r['length'])].append(r['metrics']['primary'])
    totals={k:summarize(v) for k,v in by.items() if sum(x[0] for x in v)}
    n=sum(r['diagnostics']['sampled'] for r in rows)
    return dict(metrics=totals,kl_count=n,kl=sum(r['diagnostics']['kl_sum'] for r in rows)/n if n else None,
                high_margin_flips=sum(r['diagnostics']['high_margin_flips'] for r in rows))

def compare(a,b):
    if len(a)!=len(b) or any((x['origin'],x['domain'])!=(y['origin'],y['domain']) for x,y in zip(a,b,strict=True)):
        raise ValueError('not paired')
    def array(rows):return np.array([v['metrics']['primary'] for v in rows],'d')
    u,v=array(a),array(b)
    ans=paired(u,v,[x['domain'] for x in a])
    ans['excess_nll']=float((u[:,1]-v[:,1]).sum()/u[:,0].sum())
    return ans

@torch.inference_mode()
def evaluate(engine,records,chat,device,root,teacher_root,save_teacher=False):
    starts=np.cumsum([0]+[int(a[1:,1].sum()) if chat else len(a)-1 for r,a in records])
    allrows=[]
    for j,batch in enumerate(grouped(records)):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        dest=root/f'{j:05}.json'
        reference=teacher_root/f'{j:05}.safetensors'
        meta=teacher_root/dest.name
        if dest.exists():
            result=read(dest)
            if result['batch']!=batch or result['cache']!=sha(reference):raise ValueError('stale batch')
            allrows.extend(result['rows'])
            continue
        if not save_teacher:
            if read(meta)['cache']!=sha(reference):raise ValueError('teacher integrity')
            cache=load_file(reference)
        else:cache={}
        x,valid=batchify(records,batch,device)
        if hasattr(engine,'model'):
            hidden=engine.model(input_ids=x[:,:,0],attention_mask=valid,use_cache=False).last_hidden_state
        else:out=engine.run(x[:,:,0].cpu().numpy(),op=1)
        rows=[]
        for i,k in enumerate(batch):
            entry,a=records[k]
            n=len(a)-1
            if hasattr(engine,'model'):
                logits=torch.cat([engine.lm_head(hidden[i,l:min(n,l+256)]) for l in range(0,n,256)])
            else:logits=torch.from_numpy(out[i,:n].copy()).to(device)
            prefix=str(i)+'.'
            ref=None if save_teacher else {s[len(prefix):]:v.to(device) for s,v in cache.items() if s.startswith(prefix)}
            values,diag,aux=measure(a,logits,ref,chat,int(starts[k]))
            if save_teacher:cache.update({prefix+s:v.cpu().contiguous() for s,v in aux.items()})
            rows.append(dict(index=k,origin=entry['origin'],source=entry['source'],domain=entry.get('domain',entry['source']),
                length=len(a),metrics=values,diagnostics=diag))
            del logits,aux
        if save_teacher:
            reference.parent.mkdir(parents=True,exist_ok=True)
            temp=reference.with_suffix('.partial')
            save_file(cache,str(temp))
            with temp.open('rb') as f:os.fsync(f.fileno())
            os.replace(temp,reference)
        atomic(dest,dict(batch=batch,rows=rows,cache=sha(reference)))
        allrows.extend(rows)
        if j%20==0:print('completed batch',j,len(allrows),flush=True)
    ordered=sorted(allrows,key=lambda x:x['index'])
    if [v['index'] for v in ordered]!=list(range(len(records))):raise ValueError('coverage')
    if sum(r['metrics']['primary'][0] for r in ordered)!=starts[-1]:raise ValueError('predictions')
    return ordered

def loaded(key,path,kind,backend,device):
    if kind=='bf16':
        return AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                  local_files_only=True).eval().to(device)
    return model.load(path,backend,device,version=2)

def run(key,label,name='main',backend='decoded'):
    folder,entry,freeze=gate(key,label)
    ref_path,_,_=gate(key,'bf16')
    records=panel(key,name)
    chat=key.endswith('Instruct') and name=='main'
    code={p:sha(p) for p in ['evaluation/tokens.py','walshlm/dev.py','walshlm/metrics.py',
                            'walshlm/model.py','walshlm/codec.py','walshlm/loader.py','walshlm/wide.py','walshlm/page.py','walshlm/variable.py','walshlm/data.py']}
    spec=dict(freeze=freeze,checkpoint=key,split=name,input=inputs_digest(records),code=code,torch=str(torch.__version__))
    cache=Path('.local/quality')/key/ident(spec)
    master=label=='bf16' and backend=='decoded'
    worker=cache/backend/label
    teacher=cache/'decoded/bf16'
    if not master and not (teacher/'complete.json').exists():raise ValueError('measure BF16 first')
    if backend=='triton':
        if entry['kind']=='bf16':raise ValueError('use decoded BF16 control')
        worker=worker/sha('walshlm/packed.py')
    if backend not in ('decoded','triton'):raise ValueError(backend)
    start=time.time()
    engine=loaded(key,folder,entry['kind'],backend,'cuda')
    records=evaluate(engine,records,chat,'cuda',worker,teacher,save_teacher=master)
    result=dict(spec=spec,method=label,backend=backend,artifact=entry['hashes'].get('packed.safetensors',
        entry['hashes'].get('model.safetensors')),summary=aggregate(records),items=records)
    if not master:result['bf16']=compare(records,read(teacher/'complete.json')['items'])
    if backend=='triton':result['implementation']=sha('walshlm/packed.py')
    atomic(worker/'complete.json',result)
    path=Path('results/quality')/key/backend/name/(label+'.json')
    if path.exists() and read(path)!=result:raise ValueError('archive superseded results first')
    atomic(path,result)
    print(key,label,name,backend,result['summary']['metrics']['primary'],time.time()-start,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
