"""Independent offline implementation of the pinned SmolLM2 core tasks.
Sources and revisions in PROTOCOL.md. No scoring is performed at import or prompt preparation.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
import json,re,random,zipfile,string
import numpy as np
from walshlm.split import ROOT,PINS,file,rows,stable
from walshlm.queue import read,sha

CHOICES=('hellaswag','arc:easy','arc:challenge','piqa','mmlu_pro')
BASE=('commonsense_qa','trivia_qa','winogrande','openbook_qa')
LIMIT=2048
BBHROOT=ROOT/'lighteval/big_bench_hard'/PINS['lighteval/big_bench_hard']['sha']/'data'
def suite(chat):
    if chat:
        bbh=sorted('bbh:'+p.stem for p in BBHROOT.glob('*.json'))
        if len(bbh)!=27:raise ValueError('BBH coverage')
        return ['ifeval',*CHOICES,*bbh,'gsm8k']
    return [*CHOICES,*BASE,'gsm8k']

def examples(task,train=False):
    if train and task!='gsm8k':raise ValueError(task)
    if task.startswith('bbh:'):
        if task not in suite(True):raise ValueError(task)
        yield from read(BBHROOT/(task.split(':')[1]+'.json'))['examples']
    elif task=='ifeval':
        with file('google/IFEval','*.jsonl').open() as f:
            for line in f:yield json.loads(line)
    elif task in ('piqa','winogrande'):
        folder='physicaliqa-train-dev' if task=='piqa' else 'winogrande_1.1'
        with zipfile.ZipFile(ROOT/'upstream'/(task+'.zip')) as z:
            with z.open(folder+'/dev.jsonl') as f,z.open(folder+'/dev-labels.lst') as labels:
                for line,gold in zip(f,labels,strict=True):
                    row=json.loads(line)
                    if task=='piqa':row['label']=int(gold)
                    else:row['answer']=gold.strip().decode()
                    yield row
    elif task=='hellaswag':
        p=ROOT/'Rowan/hellaswag/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet'
        if sha(p)!='899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd':raise ValueError('HellaSwag source')
        yield from rows(p)
    else:
        key,pattern={
          'arc:easy':('allenai/ai2_arc','ARC-Easy/test*.parquet'),
          'arc:challenge':('allenai/ai2_arc','ARC-Challenge/test*.parquet'),
          'mmlu_pro':('TIGER-Lab/MMLU-Pro','data/test*.parquet'),
          'commonsense_qa':('tau/commonsense_qa','data/validation*.parquet'),
          'trivia_qa':('mandarjoshi/trivia_qa','rc.nocontext/validation*.parquet'),
          'gsm8k':('openai/gsm8k','main/'+('train' if train else 'test')+'*.parquet'),
          'openbook_qa':('allenai/openbookqa','main/test*.parquet')
        }[task]
        yield from rows(file(key,pattern))

@dataclass(frozen=True)
class Item:
    task:str
    query:str
    choices:tuple
    gold:int
    index:int
    def output(self):return self.choices[self.gold]
    @property
    def key(self):return stable(f'{self.task}\n{self.index}\n{self.query}')
    @property
    def generation(self):return self.task in ('ifeval','gsm8k','trivia_qa') or self.task.startswith('bbh:')

def trivia(text):
    return text.lower().translate(str.maketrans('','',string.punctuation))

def build(task,i,r):
    def qa(s):return 'Question: '+s+'\nAnswer:'
    if task=='hellaswag':
        def clean(s):return re.sub(r'\[.*?\]','',s.replace(' [title]','. ')).replace('  ',' ')
        q=clean(r['activity_label']+': '+r['ctx_a']+' '+r['ctx_b'].capitalize()+' ')
        choices=tuple(' '+clean(s) for s in r['endings'])
        gold=int(r['label'])
    elif task.startswith('arc:') or task in ('commonsense_qa','openbook_qa'):
        q=r.get('question',r.get('question_stem'))
        if task.startswith('arc:'):q=qa(q)
        choices=tuple(' '+s for s in r['choices']['text'])
        labels='ABCDE' if task=='openbook_qa' else r['choices']['label']
        gold=labels.index(r['answerKey'].strip())
    elif task=='mmlu_pro':
        choices=tuple(string.ascii_uppercase[:len(r['options'])])
        q='The following are multiple choice questions (with answers) about '+r['category'].replace('_',' ')+'.\n\n'
        q+=r['question']+'\n'+''.join(a+'. '+b+'\n' for a,b in zip(choices,r['options'],strict=True))+'Answer:'
        gold=int(r['answer_index'])
    elif task=='winogrande':
        q,tail=r['sentence'].split('_')
        choices=tuple(r['option'+str(j)]+' '+tail.strip() for j in (1,2))
        gold=int(r['answer'])-1
    elif task=='piqa':
        q=qa(r['goal'])
        choices=(' '+r['sol1'],' '+r['sol2'])
        gold=int(r['label'])
    elif task=='gsm8k':q,choices,gold=qa(r['question']),(' '+r['answer'],),0
    elif task=='trivia_qa':
        q=qa(r['question'])
        keep=[]
        for s in sorted(r['answer']['aliases']):
            if not keep or not s.startswith(keep[-1]):keep.append(s)
        choices,gold=(tuple(map(trivia,keep)),),0
    elif task.startswith('bbh:'):q,choices,gold=qa(r['input'])+' ',(r['target'],),0
    elif task=='ifeval':q,choices,gold=r['prompt'],('',),0
    else:raise ValueError(task)
    if not 0<=gold<len(choices):raise ValueError((task,i,'invalid gold'))
    return Item(task,q,choices,gold,i)

def balanced(pool):
    rng=random.Random(0)
    by_label=defaultdict(list)
    for r in pool:by_label[r.output()].append(r)
    by_count=defaultdict(list)
    for k in sorted(by_label):by_count[len(by_label[k])].append(k)
    sequence=[]
    for n in sorted(by_count,reverse=True):
        labels=by_count[n]
        rng.shuffle(labels)
        sequence.extend(labels)
    out=[]
    for k in cycle(sequence):
        group=by_label[k]
        if group:out.append(group.pop(rng.randrange(len(group))))
        if len(out)==min(4,len(pool)):break
    return out

def order(task):
    pool=[build(task,i,r) for i,r in enumerate(examples(task))]
    rng=random.Random(42)
    ordered=pool.copy()
    rng.shuffle(ordered)
    train=[]
    if task.startswith('bbh:'):train=balanced(pool)
    if task=='gsm8k':train=[build(task,i,r) for i,r in enumerate(examples(task,True))]
    for x in ordered:
        if task=='gsm8k':shots=rng.sample(train,5)
        elif task.startswith('bbh:'):shots=[s for s in train if (x.query,x.choices)!=(s.query,s.choices)][:3]
        else:shots=[]
        yield x,shots

def render(tok,chat,item,shots):
    if not chat:return '\n\n'.join([s.query+s.output() for s in shots]+[item.query])
    turns=[]
    for s in shots:
        turns.extend([dict(role='user',content=s.query),dict(role='assistant',content=s.output())])
    turns.append(dict(role='user',content=item.query))
    return tok.apply_chat_template(turns,tokenize=False,add_generation_prompt=True)

def context(tok,chat,item,shots):
    gen={'gsm8k':256,'trivia_qa':20,'ifeval':1280}.get(item.task)
    for retain in range(len(shots),-1,-1):
        text=render(tok,chat,item,shots[:retain])
        ids=tok.encode(text,add_special_tokens=False,verbose=False)
        if len(ids)+(gen or 0)<=LIMIT or item.task=='ifeval' or not retain:break
    budget=gen if gen is not None else (max(1,LIMIT-len(ids)) if item.generation else 0)
    effective=ids[-(LIMIT-budget):]
    stops=[] if chat else (['Question:','Question'] if item.generation else [])
    return text,effective,retain,budget,stops,len(ids)-len(effective)

def pair(tok,text,end):
    left=text.rstrip()
    joint=tok.encode(text+end,add_special_tokens=False,verbose=False)
    first=tok.encode(left,add_special_tokens=False,verbose=False)
    if len(joint)==len(first):first=joint[:len(first)-1]
    ids=first+joint[len(first):]
    n=len(ids)-len(first)
    if not first or n<=0 or n>=LIMIT:raise ValueError('bad continuation')
    return ids[-LIMIT:],n,max(0,len(ids)-LIMIT)

def char_scores(choices,ll):
    return [v/(len(s)-int(s.startswith(' '))) for s,v in zip(choices,ll,strict=True)]

def number(text):
    m=re.search(r'#### (-?[0-9.,]+)',text)
    return m.group(1).replace(',','') if m else '[invalid]'

def exact(item,reply):
    if not reply:return False
    s=reply.strip()
    if item.task=='trivia_qa':return trivia(s) in [a.strip() for a in item.output()]
    if item.task=='gsm8k':return number(s)==number(item.output().strip())
    if item.task.startswith('bbh:'):return s==item.output().strip()
    raise ValueError(item.task)
