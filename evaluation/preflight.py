"""Count every core example before freeze, hash inputs and masks, run no inference."""
from pathlib import Path
from collections import Counter
import hashlib,sys
import numpy as np
from transformers import AutoTokenizer
from walshlm.queue import atomic,read,sha,canon
from . import core as c

def inputs(task,tok,chat):
    for item,shots in c.order(task):
        txt,ids,used,budget,stops,truncated=c.context(tok,chat,item,shots)
        choices=[] if item.generation else [c.pair(tok,txt,end) for end in item.choices]
        yield item,dict(id=item.key,index=item.index,source_shots=[s.index for s in shots[:used]],prompt=c.stable(txt),
              input=ids,budget=budget,stops=stops,truncated=truncated,choices=choices)

def check(name,tok,chat):
    digest=hashlib.sha256()
    log=Counter()
    lens=Counter()
    keys=set()
    for x,row in inputs(name,tok,chat):
        if x.key in keys:raise ValueError((name,x.index,'duplicate item ID'))
        keys.add(x.key)
        n=len(row['input'])
        lens[n]+=1
        log['prompts']+=1
        log['input_tokens']+=n
        log['truncated_prompts']+=int(row['truncated']>0)
        log['truncated_input_tokens']+=row['truncated']
        log['shots_'+str(len(row['source_shots']))]+=1
        log['max_generated_tokens_sum']+=row['budget']
        if not x.generation:
            c.char_scores(x.choices,[0.]*len(x.choices))
            for ids,num,trim in row['choices']:
                log['choices']+=1
                log['choice_tokens']+=num
                log['choice_prefill_tokens']+=len(ids)-1
                log['truncated_pairs']+=int(trim>0)
                if not 0<num<len(ids)<=c.LIMIT:raise ValueError('choice shape')
        digest.update(canon(row))
    return dict(**log,sha256=digest.hexdigest(),max_input_tokens=max(lens))

def main():
    ref=read(Path('results/prompt-check.json'))['tasks']
    data={}
    for chat in (False,True):
        suffix='-Instruct' if chat else ''
        tok=AutoTokenizer.from_pretrained('.local/models/SmolLM2-135M'+suffix,local_files_only=True)
        data[suffix or 'Base']=items={}
        for name in c.suite(chat):
            f=Path('.local/preflight')/('chat' if chat else 'base')/(name+'.json')
            conf=dict(core=sha(c.__file__),script=sha(__file__),tests=sha('results/prompt-check.json'),
                      data=sha('configs/inputs.json'),chat=chat)
            if f.exists() and read(f)['config']==conf:result=read(f)['result']
            else:
                result=check(name,tok,chat)
                atomic(f,dict(config=conf,result=result))
            if result['prompts']!=ref[suffix or 'Base'][name]['count']:raise ValueError(name)
            items[name]=result
            print(chat,name,result['prompts'],result['max_input_tokens'],result.get('truncated_pairs'),flush=True)
    atomic(Path('results/task-preflight.json'),dict(tasks=data,core=sha(c.__file__),script=sha(__file__)))
if __name__=='__main__':main()

