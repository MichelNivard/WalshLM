"""Run the frozen core. Keep text, choice probabilities and generated token IDs private."""
from collections import Counter,defaultdict
from pathlib import Path
import math,sys,hashlib,time,random
import numpy as np
import torch
from transformers import AutoTokenizer
from walshlm.queue import atomic,read,sha,ident,canon
from . import core,preflight,inference
from .freeze import gate
from .tokens import loaded

def mean(xs):
    a=list(xs)
    if not a:raise ValueError('empty score')
    return math.fsum(a)/len(a)

def score_item(item,row,value,ifeval=None):
    stats=dict(id=row['id'],index=row['index'],input_tokens=len(row['input']),dropped=row['truncated'],
               shots=row['source_shots'],budget=row['budget'])
    if not item.generation:
        scores=core.char_scores(item.choices,value)
        choice=int(np.argmax(scores))
        stats.update(correct=int(choice==item.gold),choice=choice,choices=len(scores),
                     tied=int(scores.count(scores[choice])>1),dropped_pairs=sum(x[2]>0 for x in row['choices']))
        return stats
    text=value['text']
    stats.update(tokens=value['length'],finish=value['reason'],empty=value['empty'],truncated=value['truncated'])
    if item.task=='ifeval':
        from lighteval.tasks.extended.ifeval.main import ifeval_prompt,ifeval_metric
        from langdetect import DetectorFactory
        DetectorFactory.seed=0
        doc=ifeval_prompt(ifeval,'ifeval')
        if doc.query!=item.query:raise ValueError('IFEval mismatch')
        # Random parameters in the reference checks must be identical across methods.
        random.seed(item.index)
        np.random.seed(item.index)
        details=ifeval_metric([text],doc)
        stats['families']=doc.specific['instructions_id_list']
        for k,v in details.items():stats[k]=list(map(int,v)) if isinstance(v,list) else int(v)
    else:
        stats['correct']=int(core.exact(item,text))
        stats['invalid']=int(not text.strip() or (item.task=='gsm8k' and core.number(text)=='[invalid]'))
    return stats

def summary(name,rows):
    n=len(rows)
    if not n or len({x['id'] for x in rows})!=n:raise ValueError('coverage')
    info=dict(n=n,input_truncations=sum(x['dropped']>0 for x in rows),
              shot_counts=dict(Counter(str(len(x['shots'])) for x in rows)))
    if 'finish' in rows[0]:
        info.update(tokens=sum(x['tokens'] for x in rows),termination=dict(Counter(r['finish'] for r in rows)),
                    empty=sum(x['empty'] for x in rows),invalid=sum(x.get('invalid',0) for x in rows))
    else:info.update(tied=sum(x['tied'] for x in rows),dropped_pairs=sum(x['dropped_pairs'] for x in rows))
    if name!='ifeval':
        info['score']=mean(x['correct'] for x in rows)
        return info
    metrics={}
    families=defaultdict(dict)
    for version in ('strict','loose'):
        prompt='prompt_level_'+version+'_acc'
        inst='inst_level_'+version+'_acc'
        metrics[prompt]=mean(x[prompt] for x in rows)
        values=defaultdict(list)
        for r in rows:
            for k,v in zip(r['families'],r[inst],strict=True):values[k].append(v)
        metrics[inst]=mean(v for a in values.values() for v in a)
        for k,vs in values.items():families[k].update(n=len(vs),**{version:mean(vs)})
    return dict(info,score=mean(metrics.values()),metrics=metrics,families=dict(families))

def aggregate(tasks,chat):
    if set(tasks)!=set(core.suite(chat)):raise ValueError('incomplete core')
    scores=defaultdict(list)
    for k,item in tasks.items():scores[k.split(':')[0]].append(item['score'])
    grouped={k:mean(v) for k,v in scores.items()}
    return dict(tasks=tasks,group_scores=grouped,mean=mean(grouped.values()))

def get_items(name,tok,chat):
    rows=list(preflight.inputs(name,tok,chat))
    m=read(Path('results/task-preflight.json'))
    if m['core']!=sha(core.__file__) or m['script']!=sha(preflight.__file__):raise ValueError('preflight code')
    ref=m['tasks']['-Instruct' if chat else 'Base'][name]
    digest=hashlib.sha256()
    for x,r in rows:digest.update(canon(r))
    if ref['sha256']!=digest.hexdigest() or ref['prompts']!=len(rows):raise ValueError('changed prompts')
    return rows

def save_result(path,out):
    if path.exists() and read(path)!=out:raise ValueError('archive superseded results first')
    atomic(path,out)

def checkpointed(f,path,batch):
    signature=ident(batch)
    if not path.exists():
        values=f()
        atomic(path,dict(key=signature,digest=ident(values),values=values))
    d=read(path)
    if d['key']!=signature or d['digest']!=ident(d['values']) or len(d['values'])!=len(batch):
        raise ValueError('corrupt result or changed batch')
    return d['values']

def perform(engine,tok,device,root,name,items,batch_size=16):
    rows=[]
    gen=items[0][0].generation
    size=64 if gen else 256
    extra=list(core.examples(name)) if name=='ifeval' else None
    for start in range(0,len(items),size):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        part=items[start:start+size]
        batch=[r for x,r in part]
        def forward():
            if gen:return inference.generate(engine,tok,batch,device,batch_size=batch_size)
            return inference.likelihoods(engine,batch,device)
        result=checkpointed(forward,root/name/f'{start:05}.json',batch)
        for (x,r),v in zip(part,result,strict=True):
            rows.append(score_item(x,r,v,extra[x.index] if extra else None))
        if gen or start%2048==0:print(name,len(rows),'of',len(items),flush=True)
    return rows

def run(key,label):
    folder,entry,freeze=gate(key,label)
    chat=key.endswith('Instruct')
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    spec=dict(key=key,method=label,freeze=freeze,torch=str(torch.__version__),batch_size=16,
              choice_batch_tokens=4096,context=core.LIMIT,eos=tok.eos_token_id,
              code={f:sha(f) for f in ('evaluation/core_run.py','evaluation/core.py','evaluation/inference.py',
                'evaluation/tokens.py','walshlm/model.py','walshlm/codec.py','walshlm/loader.py','walshlm/wide.py','walshlm/page.py','walshlm/variable.py','evaluation/preflight.py')})
    cache=Path('.local/core')/key/ident(spec)
    dest=Path('results/core')/key/label
    engine=loaded(key,folder,entry['kind'],'decoded','cuda')
    tasks={}
    for name in core.suite(chat):
        start=time.monotonic()
        items=get_items(name,tok,chat)
        rows=perform(engine,tok,'cuda',cache,name,items)
        tasks[name]=summary(name,rows)
        output=dict(spec=ident(spec),summary=tasks[name],stops=items[0][1]['stops'],items=rows)
        save_result(dest/(name.replace(':','-')+'.json'),output)
        print(key,label,name,tasks[name]['score'],time.monotonic()-start,flush=True)
    save_result(dest/'all.json',dict(spec=spec,**aggregate(tasks,chat)))

if __name__=='__main__':run(*sys.argv[1:])
