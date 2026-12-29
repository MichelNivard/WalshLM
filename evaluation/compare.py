"""Verify isolated offline prompt assembly, tokenization and score functions against LightEval.
Never load a checkpoint or generate any model answer. Keep all examples and responses private.
"""
from pathlib import Path
import random,sys,hashlib
from types import SimpleNamespace
import numpy as np
from transformers import AutoTokenizer
from . import core as c
from walshlm.queue import atomic,sha
sys.path.insert(0,str(Path('.local').absolute()))
from refs import tasks
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.models.abstract_model import LightevalModel
from lighteval.tasks.extended.ifeval.main import ifeval_prompt,ifeval_metric
from lighteval.metrics.metrics import Metrics

class Model:
    max_length=c.LIMIT
    add_special_tokens=False
    def __init__(self,key):
        self.tokenizer=AutoTokenizer.from_pretrained('.local/models/'+key,local_files_only=True)
    def tok_encode(self,s,add_special_tokens=False):return self.tokenizer.encode(s,add_special_tokens=add_special_tokens,verbose=False)

def check(model,chat,name,count):
    cfg=next((x for x in tasks.TASKS_TABLE if x.name==name),None)
    prompter=ifeval_prompt if name=='ifeval' else cfg.prompt_function
    data=list(c.examples(name))
    train=[]
    if name.startswith('bbh:') or name=='gsm8k':
        train=[prompter(r,name) for r in (c.examples(name,True) if name=='gsm8k' else data)]
    task=SimpleNamespace(generation_size=1280 if name=='ifeval' else cfg.generation_size,
        fewshot_selection='random_sampling_from_train' if name=='gsm8k' else 'balanced',
        fewshot_split='train',fewshot_docs=lambda:train)
    manager=PromptManager(task,model)
    rng=random.Random(42)
    ids=list(range(len(data)))
    rng.shuffle(ids)
    digest=hashlib.sha256()
    cases,comparisons,pairs=0,0,0
    for j,(item,shots) in enumerate(c.order(name)):
        if j>=count:break
        assert item.index==ids[j],(name,j,'order')
        doc=prompter(data[item.index],name)
        nshots=5 if name=='gsm8k' else (3 if name.startswith('bbh:') else 0)
        ref,num=manager._single_turn_context(doc,nshots,0,rng,truncate_few_shots=name!='ifeval',use_chat_template=chat)
        text,encoded,retain,budget,stops,truncated=c.context(model.tokenizer,chat,item,shots)
        if ref!=text or max(0,num)!=retain:raise ValueError((name,j,'prompt',num,retain,len(ref),len(text)))
        digest.update(ref.encode())
        cases+=1
        if name=='ifeval':
            ans=ifeval_metric(['example answer'],doc)
            assert len(ans)==4
            comparisons+=1
            continue
        metric=cfg.metric[0].sample_level_fn
        if item.generation:
            for a in ('invalid answer','',doc.get_golds()[0],'  '+doc.get_golds()[0]+' \n','#### -1,200.5'):
                y=metric(golds=doc.get_golds(),predictions=[a])
                assert bool(y)==c.exact(item,a),(name,j,'extraction',comparisons)
                comparisons+=1
        else:
            assert list(item.choices)==doc.choices and item.gold==doc.gold_index,(name,j,'choices')
            for val in doc.choices:
                a,b=LightevalModel.tok_encode_pair(model,ref,val)
                x,n,dropped=c.pair(model.tokenizer,text,val)
                assert (a+b)[-c.LIMIT:]==x and n==len(b),(name,j,'pair')
                pairs+=1
            for z in range(len(doc.choices)+5):
                ll=np.random.default_rng(z).uniform(-5,-1,len(doc.choices)).tolist()
                y=metric(gold_ixs=[doc.gold_index],choices_logprob=ll,choices_tokens=None,
                         unconditioned_logprob=None,formatted_doc=doc)
                assert int(y)==int(np.argmax(c.char_scores(item.choices,ll))==item.gold),(name,j,'scoring')
                comparisons+=1
    return dict(count=len(data),prompts=cases,prompt_hash=digest.hexdigest(),synthetic_scores=comparisons,choice_pairs=pairs)

if __name__=='__main__':
    out={}
    for chat in (False,True):
        suffix='-Instruct' if chat else ''
        model=Model('SmolLM2-135M'+suffix)
        large=Model('SmolLM2-1.7B'+suffix)
        assert model.tokenizer.backend_tokenizer.to_str()==large.tokenizer.backend_tokenizer.to_str()
        assert model.tokenizer.chat_template==large.tokenizer.chat_template
        out[suffix or 'Base']=by_task={}
        for name in c.suite(chat):
            by_task[name]=check(model,chat,name,4)
            print(chat,name,by_task[name]['count'],flush=True)
    atomic(Path('results/prompt-check.json'),dict(tasks=out,sha256={p:sha('.local/refs/'+p) for p in
           ['tasks.py','math_utils.py','smollm2_base.txt','smollm2_instruct.txt','requirements.txt']}))

