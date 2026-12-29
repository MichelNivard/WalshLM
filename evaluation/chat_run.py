"""Frozen additional chat metrics. Generated text stays in the private work tree."""
from pathlib import Path
import math,sys,hashlib
from collections import defaultdict,Counter
import numpy as np
from transformers import AutoTokenizer
from walshlm.queue import atomic,read,sha,ident
from . import auxiliary as a
from .freeze import gate
from .tokens import loaded
from .core_run import checkpointed,save_result,mean
from .inference import generate
from .sampling import sample

def panels():
    claimed=read(Path('results/extra-clean.json'))
    data=dict(behavior=list(a.diagnostics()),mt=a.mt_panel(),rewrite=list(a.rewrite_panel()))
    if (claimed['config']!=sha('configs/chat-eval.json') or claimed['matches'] or
        claimed['code']!=sha(a.__file__) or any(ident(v)!=claimed[k] for k,v in data.items())):
        raise ValueError('auxiliary prompts changed')
    return data,claimed

def encode(tok,uid,turns,budget,limit=8192):
    ids=tok.apply_chat_template(turns,tokenize=True,add_generation_prompt=True)
    if not ids or len(ids)+budget>limit:raise ValueError(('context',uid,len(ids),budget))
    return dict(id=uid,input=ids,budget=budget,stops=[])

def messages(name,row,prior=None):
    if name=='behavior':return row[3]
    if name=='rewrite':return row[2]
    if name!='mt':raise ValueError(name)
    turns=[dict(role='user',content=row[2][0])]
    if prior is not None:
        turns.extend([dict(role='assistant',content=prior),dict(role='user',content=row[2][1])])
    return turns

def reply_stats(name,row,ans,turn):
    stats=dict(id=row[0],category=row[1],turn=turn,tokens=ans['length'],empty=int(ans['empty']),
               truncated=int(ans['truncated']),ended=int(ans['reason']=='eos'))
    if name=='behavior':
        stats.update(history=row[2],**{k:v for k,v in a.diagnostic_score(ans['text'],row[4],
            ans['reason']=='eos',ans['ids']).items() if k not in stats})
    if name=='rewrite':stats.update(a.rouge(row[3]['target'],ans['text']))
    return stats

def summary(name,rows):
    def group(part):
        info=dict(n=len(part))
        metrics=['tokens','empty','ended','truncated']
        if name=='rewrite':
            metrics+=['f1']
            info['micro_rouge_l']=a.micro(part)
        if name=='behavior':
            metrics+=['exact','exact_ended','role_leak','valid_json','duplicate_4gram_fraction']
        for k in metrics:
            xs=[r[k] for r in part if r[k] is not None]
            if xs:info[k]=mean(xs)
        return info
    by=defaultdict(list)
    for r in rows:
        by['all'].append(r)
        by['category/'+r['category']].append(r)
        if name=='behavior':
            by['history/'+r['history']].append(r)
            by[r['history']+'/'+r['category']].append(r)
        if name=='mt':by['turn/'+str(r['turn'])].append(r)
    return {k:group(v) for k,v in by.items()}

def answers(engine,tok,device,root,name,rows,seed,batch_size=16):
    stats=[]
    texts={}
    limit=a.CFG[name+'_tokens']
    for turn in ([1,2] if name=='mt' else [1]):
        requests=[]
        for row in rows:
            prior=texts[row[0]][0] if turn==2 else None
            query=messages(name,row,prior)
            requests.append(encode(tok,f'{name}-{row[0]}-{turn}',query,limit))
        # Sampled requests have independent item streams. Greedy batches are deterministic.
        step=8 if seed else 64
        for start in range(0,len(requests),step):
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            batch=requests[start:start+step]
            def make():
                if seed is None:return generate(engine,tok,batch,device,batch_size=batch_size)
                # Own-history prompts can have different lengths and hence different grouping across models.
                return sample(engine,tok,batch,device,seed,batch_size=1 if name=='mt' else 8)
            results=checkpointed(make,root/f'turn-{turn}-{start:05}.json',batch)
            for row,ans,request in zip(rows[start:start+step],results,batch,strict=True):
                texts.setdefault(row[0],[]).append(ans['text'])
                stats.append(dict(reply_stats(name,row,ans,turn),prompt_tokens=len(request['input'])))
            print(name,turn,seed,start+len(batch),len(requests),flush=True)
    if len(texts)!=len(rows):raise ValueError('coverage')
    return stats,{str(k):v for k,v in texts.items()}

def spec(key,label,freeze):
    code={p:sha(p) for p in ['evaluation/chat_run.py','evaluation/sampling.py','evaluation/auxiliary.py','evaluation/core_run.py',
              'evaluation/inference.py','evaluation/tokens.py','walshlm/model.py','walshlm/codec.py','walshlm/loader.py','walshlm/wide.py','walshlm/page.py','walshlm/variable.py']}
    return dict(freeze=freeze,key=key,method=label,code=code,config=sha('configs/chat-eval.json'),batch_size=16,
                sample_batch={'mt':1,'behavior':8,'rewrite':8},max_sample_prompt_tokens=8192)

def location(spec):
    return Path('.local/chat')/spec['key']/ident(spec)

def private(key,label,freeze,name='mt',sampling='greedy'):
    s=spec(key,label,freeze)
    d=read(Path('results/chat')/key/label/f'{name}-{sampling}.json')
    p=location(s)/name/sampling/'answers.json'
    if d['spec']!=s or sha(p)!=d['digest']:raise ValueError('answer checksum')
    return read(p)

def run(key,label):
    if not key.endswith('-Instruct'):raise ValueError(key)
    folder,entry,freeze=gate(key,label)
    data,meta=panels()
    cfg=spec(key,label,freeze)
    root=location(cfg)
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    engine=loaded(key,folder,entry['kind'],'decoded','cuda')
    for seed in [None,*a.CFG['sampling']['seeds']]:
        kind=str(seed or 'greedy')
        for name,all_rows in data.items():
            rows=all_rows if seed is None else [all_rows[i] for i in meta['sampling'][name]]
            work=root/name/kind
            stats,texts=answers(engine,tok,'cuda',work,name,rows,seed)
            p=work/'answers.json'
            save_result(p,texts)
            out=dict(spec=cfg,name=name,seed=seed,items=stats,summary=summary(name,stats),digest=sha(p))
            dest=Path('results/chat')/key/label/f'{name}-{kind}.json'
            save_result(dest,out)
            print(key,label,name,kind,out['summary']['all'],flush=True)

if __name__=='__main__':run(*sys.argv[1:])
