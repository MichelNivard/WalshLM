"""Repeat fixed prefixes and a stratified sample of generated tasks on the deployed paths."""
from collections import defaultdict
from pathlib import Path
import gc,sys,os,time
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
                rows.append(dict(score,reply=v['digest'],prompt=ident(req['input'])))
                prior=v['text']
        stats[name]=dict(items=rows,summary=chat_run.summary(name,rows))
        print('generation',name,len(rows),flush=True)
    return stats

@torch.inference_mode()
def prefixes(engine,records,chat,device,work,teacher,master):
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
            cache={} if master else load_file(reference)
            if not master and read(teacher/dest.name)['teacher']!=sha(reference):raise ValueError('teacher cache')
            for j in range(0,len(a)-1,512):
                # Include one extra label in the target array. Only inputs before this label enter the cache.
                b=a[j:j+513]
                logits=torch.from_numpy(engine.run(b[None,:-1,0],j==0,1)[0].copy()).to(device)
                prefix=str(j)+'.'
                ref=None if master else {k[len(prefix):]:v.to(device) for k,v in cache.items() if k.startswith(prefix)}
                m,d,t=tokens.measure(b,logits,ref,chat,offset+int(totals['primary'][0]))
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
            atomic(dest,dict(row=row,teacher=sha(reference),digest=ident(row)))
        record=read(dest)
        row=record['row']
        n=int(a[1:,1].sum()) if chat else len(a)-1
        if (sha(reference)!=record['teacher'] or ident(row)!=record['digest'] or
            row['metrics']['primary'][0]!=n or row['origin']!=entry['origin']):raise ValueError('prefix cache')
        out.append(row)
        offset+=n
    summary=tokens.aggregate(out)
    if summary['kl_count']!=(offset+127)//128:raise ValueError('sample coverage')
    return dict(items=out,summary=summary)

def evaluate(key,case,shared,records,tok,main,other):
    master=case['runtime']=='torch' and case['backend']=='bf16'
    chat=key.endswith('Instruct')
    ggml=case['runtime']=='ggml'
    file=Path(case['model'])
    if not ggml:file=file/('model.safetensors' if master else 'packed.safetensors')
    if digest(file)!=case['artifact'] or case['manifest']!=shared['freeze']:raise ValueError('artifact')
    spec=dict(shared=shared,case={k:v for k,v in case.items() if k not in ('model','bin')},
              implementation=implementation(case['runtime']))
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
    elif case['runtime']=='decoded':
        class Decoded(TorchSession):
            def __init__(self):
                self.engine=tokens.loaded(key,case['model'],'fit','decoded','cuda')
                self.device='cuda'
                self.torch=torch
                self.past=None
        engine=Decoded()
    else:engine=TorchSession(case['model'],case['backend'],version=case['version'])
    with engine:
        # Exercise the callback even if all prefix rows were checkpointed before an interruption.
        if ggml:engine.run(records[0][1][None,:4,0],True,0)
        data=prefixes(engine,records,chat,'cuda',work,teacher,master)
        result=run_gen(engine,tok,work,main,other)
    evidence={}
    if ggml:
        depth=read(Path('.local/models')/key/'config.json')['num_hidden_layers'] if case['backend']=='hip' else 0
        evidence=dict(buffers=weights(log,depth,1),placement=placement(log,dict(topology='single')))
    obj=dict(spec=spec,**data,generation=result,offload=evidence)
    core_run.save_result(dest,obj)
    atomic(work/'receipt.json',dict(sha256=sha(dest),spec=ident(spec)))
    print('complete',dest,data['summary']['metrics']['primary'],flush=True)

def run(key,*labels):
    source,_,freeze=gate(key,'bf16')
    if torch.cuda.device_count()!=1:raise ValueError('one GPU per deployed check')
    cases=deployed_models(key)
    cases.extend([dict(c,runtime='decoded',backend='decoded') for c in cases if c['backend']=='triton'])
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    chat=key.endswith('Instruct')
    records=subset(tokens.panel(key,'main'),chat)
    main,other=tasks(tok,chat)
    inputs={k:[r['id'] for _,r in v] for k,v in main.items()}
    inputs.update({k:[r[0] for r in v] for k,v in other.items()})
    shared=dict(key=key,freeze=freeze,input=tokens.inputs_digest(records),generated=inputs,
        batch=1,prefill_tokens=512,seed=SEED,version=str(torch.__version__),code={p:sha(p) for p in [
            'evaluation/tokens.py','evaluation/inference.py','evaluation/core_run.py',
            'evaluation/chat_run.py','evaluation/auxiliary.py','evaluation/core.py','evaluation/preflight.py',
            'runtime/latency.py','runtime/client.py','runtime/qualification.py','runtime/measure.py',
            'configs/chat-eval.json','results/task-preflight.json','results/extra-clean.json']})
    shared['code']['evaluation/deployed.py']=sha(__file__)
    for case in sorted(cases,key=lambda c:c['label']!='bf16'):
        if labels and case['label'] not in labels and case['label']!='bf16':continue
        evaluate(key,case,shared,records,tok,main,other)
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':run(*sys.argv[1:])
