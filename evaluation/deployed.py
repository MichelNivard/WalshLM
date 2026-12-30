"""Repeat fixed prefixes and a stratified sample of generated tasks on the deployed paths."""
from collections import defaultdict
from pathlib import Path
import gc,sys,os,math
import numpy as np
import torch
from safetensors.torch import load_file,save_file
from transformers import AutoTokenizer
from walshlm.queue import atomic,read,sha,ident
from runtime.latency import Worker,TorchSession
from runtime.measure import deployed_models,implementation,digest,placement,stop
from runtime.qualification import weights
from . import core_run,chat_run,inference,tokens
from .freeze import gate

SEED=104729

def pick(rows,count,stratum,uid):
    groups=defaultdict(list)
    for row in rows:groups[stratum(row)].append(row)
    result=[]
    rng=np.random.default_rng(SEED)
    for group in sorted(groups):
        block=sorted(groups[group],key=uid)
        result.extend(block[i] for i in rng.permutation(len(block))[:count])
    if not result:raise ValueError('empty subset')
    return result

def subset(rows,chat):
    return pick(rows,8 if chat else 3,
        lambda x:(x[0]['domain'],0 if chat else len(x[1])),lambda x:x[0]['origin'])

def tasks(tok,chat):
    main={}
    names=['gsm8k','ifeval'] if chat else ['gsm8k','trivia_qa']
    for name in names:
        rows=core_run.get_items(name,tok,chat)
        main[name]=pick(rows,8,lambda x:0,lambda x:x[0].key)
    if chat:
        for name in core_run.core.suite(True):
            if name.startswith('bbh:'):
                rows=core_run.get_items(name,tok,chat)
                main[name]=pick(rows,1,lambda x:0,lambda x:x[0].key)
    other={}
    if chat:
        panels,_=chat_run.panels()
        for name,rows in panels.items():
            other[name]=pick(rows,1,lambda x:(x[1],x[2] if name=='behavior' else ''),lambda x:x[0])
    return main,other

def run_gen(engine,tok,root,main,other):
    stats={}
    def generate(req,filename):
        stop()
        y,=core_run.checkpointed(lambda:inference.generate(engine,tok,[req],'cpu',batch_size=1),
                                 root/(filename+'.json'),[req])
        return y
    for name,items in main.items():
        extra=list(core_run.core.examples(name)) if name=='ifeval' else None
        rows=[]
        for i,(item,row) in enumerate(items):
            v=generate(row,name+'/'+str(i))
            score=core_run.score_item(item,row,v,extra[item.index] if extra else None)
            rows.append(dict(score,reply=v['digest'],prompt=ident(row['input'])))
        stats[name]=dict(items=rows,summary=core_run.summary(name,rows))
        print('generation',name,len(rows),flush=True)
    for name,items in other.items():
        rows=[]
        for i,row in enumerate(items):
            prior=None
            for turn in ([1,2] if name=='mt' else [1]):
                msg=chat_run.messages(name,row,prior)
                req=chat_run.encode(tok,row[0],msg,chat_run.a.CFG[name+'_tokens'])
                v=generate(req,name+'/'+str(i)+'-'+str(turn))
                score=chat_run.reply_stats(name,row,v,turn)
                rows.append(dict(score,reply=v['digest'],prompt=ident(req['input']),prompt_tokens=len(req['input'])))
                prior=v['text']
        stats[name]=dict(items=rows,summary=chat_run.summary(name,rows))
        print('generation',name,len(rows),flush=True)
    return stats

def absolute_positions(metrics,start):
    """Translate chunk-local bins to the parent document, with a 512-token chunk stride."""
    if start==0:return
    if start<0 or start%512 or metrics['full'][0]>512:raise ValueError('unexpected position stride')
    for k in metrics:
        if k.startswith('positions_'):metrics[k]=[0.]*4
    metrics['positions_513_2048' if start<2048 else 'positions_2049_plus']=metrics['primary'].copy()

EDGES=(.05,.1,.25,.5,1.)

def pooled(parts):
    """Pool squared norms across logits, including prompt positions, before taking the ratio."""
    counts=[sum(x) for x in zip(*(p['counts'] for p in parts),strict=True)]
    changes=[sum(x) for x in zip(*(p['changes'] for p in parts),strict=True)]
    if len(counts)!=len(EDGES)+1 or not sum(counts) or any(
        not 0<=f<=n for f,n in zip(changes,counts,strict=True)):raise ValueError('margin bins')
    num=math.fsum(p['error2'] for p in parts)
    den=math.fsum(p['norm2'] for p in parts)
    if not (math.isfinite(num) and math.isfinite(den) and num>=0 and den>0):raise ValueError('drift norm')
    rms=math.sqrt(num/den)
    high=sum(changes[EDGES.index(.5)+1:])
    return dict(n=sum(counts),flips=sum(changes),counts=counts,changes=changes,above_half=high,
                largest=max(p['largest'] for p in parts),norm2=den,error2=num,relative_rms=rms,
                flag=rms>.02 or high>0)

def drift(y,ref):
    if y.ndim!=2 or y.shape!=ref.shape or not len(y) or y.shape[1]<2:raise ValueError('drift shape')
    y,ref=y.float(),ref.float()
    pair=ref.topk(2).values
    margins=pair[:,0]-pair[:,1]
    changed=y.argmax(-1)!=ref.argmax(-1)
    # Upper bounds inclusive. Argmax uses the first tied ID even if topk orders ties differently.
    bins=torch.bucketize(margins,margins.new_tensor(EDGES))
    mask=bins[:,None]==torch.arange(len(EDGES)+1,device=y.device)
    counts,changes=torch.stack([mask,mask&changed[:,None]]).sum(1).cpu().tolist()
    return pooled([dict(counts=counts,changes=changes,largest=float(margins.masked_fill(~changed,0).max()),
        norm2=float(ref.square().sum(dtype=torch.float64)),error2=float((y-ref).square().sum(dtype=torch.float64)))])

def cache_probe(engine,records):
    """One full prefill, a prefill and four cache updates, and the final-only protocol."""
    i,a=next((i,a) for i,(_,a) in enumerate(records) if len(a)>96)
    x=a[None,:96,0]
    full=torch.from_numpy(engine.run(x,True,1)[0].copy())
    engine.run(x[:,:-4],True,0)
    cached=torch.from_numpy(np.concatenate([engine.run(x[0,j:j+1],False,2)[0] for j in range(92,96)]))
    last=torch.from_numpy(engine.run(x,True,2)[0].copy())
    if int(engine.run(x,True,0)[0])!=int(last[0].argmax()):raise ValueError('argmax protocol')
    return dict(index=i,tokens=96,incremental=drift(cached,full[-4:]),last_only=drift(last,full[-1:]))

@torch.inference_mode()
def prefixes(engine,records,chat,device,work,teacher,master,reference_engine=None):
    # Stream long contexts in fixed common 512-token pieces and keep every shifted target.
    # This exercises both the cache and the packed prefill path. No cross-sequence attention.
    out=[]
    offset=0
    for i,(entry,a) in enumerate(records):
        stop()
        dest=work/f'row-{i}.json'
        reference=teacher/f'top-{i}.safetensors'
        if not dest.exists():
            totals=defaultdict(lambda:np.zeros(4,'d'))
            diag=defaultdict(float)
            parts=[]
            cache={} if master else load_file(reference)
            if not master and read(teacher/dest.name)['teacher']!=sha(reference):raise ValueError('teacher cache')
            for j in range(0,len(a)-1,512):
                # Include one extra label in the target array. Only inputs before this label enter the cache.
                b=a[j:j+513]
                logits=torch.from_numpy(engine.run(b[None,:-1,0],j==0,1)[0].copy()).to(device)
                if reference_engine is not None:
                    same=torch.from_numpy(reference_engine.run(b[None,:-1,0],j==0,1)[0].copy()).to(device)
                    parts.append(drift(logits,same))
                    del same
                prefix=str(j)+'.'
                ref=None if master else {k[len(prefix):]:v.to(device) for k,v in cache.items() if k.startswith(prefix)}
                m,d,t=tokens.measure(b,logits,ref,chat,offset+int(totals['primary'][0]))
                absolute_positions(m,j)
                if master:cache.update({prefix+k:v.contiguous().cpu() for k,v in t.items()})
                for k,v in m.items():totals[k]+=v
                for k,v in d.items():diag[k]+=v
                del logits,ref,t
            if master:
                reference.parent.mkdir(parents=True,exist_ok=True)
                tmp=reference.with_suffix('.partial')
                save_file(cache,str(tmp))
                with tmp.open('rb') as f:os.fsync(f.fileno())
                os.replace(tmp,reference)
            row=dict(index=i,origin=entry['origin'],domain=entry['domain'],source=entry['source'],
                length=len(a),metrics={k:v.tolist() for k,v in totals.items()},diagnostics=dict(diag))
            if parts:row['drift']=pooled(parts)
            atomic(dest,dict(row=row,teacher=sha(reference),digest=ident(row)))
        record=read(dest)
        row=record['row']
        n=int(a[1:,1].sum()) if chat else len(a)-1
        if (sha(reference)!=record['teacher'] or ident(row)!=record['digest'] or
            row['metrics']['primary'][0]!=n or row['origin']!=entry['origin']):raise ValueError('prefix cache')
        if ('drift' in row)!=(reference_engine is not None) or (
                'drift' in row and row['drift']['n']!=len(a)-1):raise ValueError('drift cache')
        out.append(row)
        offset+=n
    summary=tokens.aggregate(out)
    if summary['kl_count']!=(offset+127)//128:raise ValueError('sample coverage')
    return dict(items=out,summary=summary,drift=pooled([r['drift'] for r in out]) if reference_engine is not None else None)

class Decoded(TorchSession):
    def __init__(self,key,path):
        self.engine=tokens.loaded(key,path,'fit','decoded','cuda')
        self.device='cuda'
        self.devices=range(1)
        self.torch=torch
        self.past=None

def evaluate(key,case,shared,records,tok,main,other,direct):
    master=case['runtime']=='torch' and case['backend']=='bf16'
    chat=key.endswith('Instruct')
    ggml=case['runtime']=='ggml'
    file=Path(case['model'])
    if not ggml:file=file/('model.safetensors' if master else 'packed.safetensors')
    if digest(file)!=case['artifact'] or case['manifest']!=shared['freeze']:raise ValueError('artifact')
    spec=dict(shared=shared,case={k:v for k,v in case.items() if k not in ('model','bin')},
              implementation=implementation(case['runtime']))
    compare=case['backend'] in ('hip','triton') or (ggml and case['backend']=='bf16')
    if compare:
        target=direct[case['label']]
        source=Path(target['model'])
        bf16=target['backend']=='bf16'
        if digest(source/('model.safetensors' if bf16 else 'packed.safetensors'))!=target['artifact']:
            raise ValueError('wrong reference weights')
        spec['reference']=dict(runtime='torch' if bf16 else 'decoded',artifact=target['artifact'])
    root=Path('.local/deployed')/key/ident(shared)
    teacher=root/'teacher'
    work=teacher if master else root/ident(spec)
    dest=Path('results/deployed')/key/case['runtime']/(case['label']+'.json')
    if dest.exists() and (work/'receipt.json').exists():
        d=read(dest)
        if d['spec']!=spec or read(work/'receipt.json')['sha256']!=sha(dest):raise ValueError('result mismatch')
        print('verified',dest,flush=True)
        return
    if not master and not (teacher/'receipt.json').exists():raise ValueError('need committed BF16 prefix scores')
    work.mkdir(parents=True,exist_ok=True)
    log=work/'worker.log'
    if ggml:
        engine=Worker(case['bin'],case['model'],log,ngl=99,ctx=8192,verify=True)
    elif case['runtime']=='decoded':engine=Decoded(key,case['model'])
    else:engine=TorchSession(case['model'],case['backend'],version=case['version'])
    with engine:
        probe=cache_probe(engine,records)
        if compare:
            with (TorchSession(source,'bf16') if bf16 else Decoded(key,source)) as ref:
                data=prefixes(engine,records,chat,'cuda',work,teacher,master,ref)
            del ref
            gc.collect()
            torch.cuda.empty_cache()
        else:data=prefixes(engine,records,chat,'cuda',work,teacher,master)
        result=run_gen(engine,tok,work,main,other)
    evidence={}
    if ggml:
        depth=read(Path('.local/models')/key/'config.json')['num_hidden_layers'] if case['backend']=='hip' else 0
        evidence=dict(buffers=weights(log,depth,1),placement=placement(log,dict(topology='single')))
    obj=dict(spec=spec,**data,cache_probe=probe,generation=result,offload=evidence)
    if not master:
        teacher_score=read(dest.parent.parent/'torch'/'bf16.json')['summary']['metrics']['primary']
        obj['bf16']=dict(excess_nll=data['summary']['metrics']['primary']['nll']-teacher_score['nll'])
    core_run.save_result(dest,obj)
    atomic(work/'receipt.json',dict(sha256=sha(dest),spec=ident(spec)))
    print('complete',dest,data['summary']['metrics']['primary'],flush=True)

def run(key,*labels):
    source,_,freeze=gate(key,'bf16')
    if torch.cuda.device_count()!=1:raise ValueError('one GPU per deployed check')
    cases=deployed_models(key)
    direct={c['label']:c for c in cases if c['runtime']=='torch'}
    cases.extend([dict(c,runtime='decoded',backend='decoded') for c in cases if c['backend']=='triton'])
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    chat=key.endswith('Instruct')
    records=subset(tokens.panel(key,'main'),chat)
    main,other=tasks(tok,chat)
    inputs={k:[r['id'] for _,r in v] for k,v in main.items()}
    inputs.update({k:[r[0] for r in v] for k,v in other.items()})
    shared=dict(key=key,freeze=freeze,input=tokens.inputs_digest(records),generated=inputs,
        batch=1,prefill_tokens=512,seed=SEED,margin_upper=list(EDGES),version=str(torch.__version__),code={p:sha(p) for p in [
            'evaluation/tokens.py','evaluation/inference.py','evaluation/core_run.py',
            'evaluation/chat_run.py','evaluation/auxiliary.py','evaluation/core.py','evaluation/preflight.py',
            'runtime/latency.py','runtime/client.py','runtime/qualification.py','runtime/measure.py',
            'configs/chat-eval.json','results/task-preflight.json','results/extra-clean.json']})
    shared['code']['evaluation/deployed.py']=sha(__file__)
    for case in sorted(cases,key=lambda c:c['label']!='bf16'):
        if labels and case['label'] not in labels and case['label']!='bf16':continue
        evaluate(key,case,shared,records,tok,main,other,direct)
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':run(*sys.argv[1:])
