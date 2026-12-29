"""Frozen extra chat panels, local paired judge inputs and deterministic diagnostic checks."""
from pathlib import Path
import numpy as np
from collections import Counter
import json,re,hashlib
from walshlm.queue import read,sha,atomic,ident
from walshlm.split import rows,file,stable
from .setup import get

CFG=read(Path('configs/chat-eval.json'))
ROOT=Path('.local/refs/mt')
def fetch():
    for key,digest in CFG['files'].items():
        rel={'question.jsonl':'data/mt_bench/question.jsonl','judge_prompts.jsonl':'data/judge_prompts.jsonl',
             'gpt-4.jsonl':'data/mt_bench/reference_answer/gpt-4.jsonl'}.get(key,key)
        get('https://raw.githubusercontent.com/lm-sys/FastChat/'+CFG['fastchat']+'/fastchat/llm_judge/'+rel,
            ROOT/key,digest)

def records(name):
    p=ROOT/name
    if sha(p)!=CFG['files'][name]:raise ValueError(name)
    with p.open() as f:return list(map(json.loads,f))

def mt_panel():
    ref={r['question_id']:r['choices'][0]['turns'] for r in records('gpt-4.jsonl')}
    items=records('question.jsonl')
    if len(items)!=80 or len(ref)!=30 or set(ref)!={r['question_id'] for r in items if r['category'] in CFG['reference']}:
        raise ValueError('MT reference assignment')
    return [(x['question_id'],x['category'],x['turns'],ref.get(x['question_id'],[])) for x in items]

def judge_prompt(questions,ref,a,b,turn):
    """Call twice with swapped answer arguments. No model or system identifiers in the user message."""
    if turn not in (1,2) or (ref and len(ref)!=2):raise ValueError('turn')
    prompts={p['name']:p for p in records('judge_prompts.jsonl')}
    name=('pair-math-v1' if ref else 'pair-v2')+('-multi-turn' if turn==2 else '')
    template=prompts[name]
    if template['output_format']!='[[A]]':raise ValueError('judge output')
    fields={'question':questions[0],'answer_a':a[0],'answer_b':b[0]}
    for i in range(turn):
        fields['question_'+str(i+1)]=questions[i]
        fields['answer_a_'+str(i+1)]=a[i]
        fields['answer_b_'+str(i+1)]=b[i]
        if ref:fields['ref_answer_'+str(i+1)]=ref[i]
    return [dict(role='system',content=template['system_prompt']),dict(role='user',content=template['prompt_template'].format(**fields))]

def verdict(reply):
    values=set(re.findall(r'\[\[([ABC])\]\]',reply))
    if len(values)!=1:return None
    return {'A':1,'B':-1,'C':0}[values.pop()]

def reconcile(ab,ba):
    if ab is None or ba is None:return dict(outcome='invalid',disagree=None,reversal=None)
    return dict(outcome='tie' if ab!=-ba or ab==0 else ('win' if ab==1 else 'loss'),
                disagree=int(ab!=-ba),reversal=int(ab*ba==1))

def rewrite_panel():
    for j,r in enumerate(rows(file('gabrielmbmb/OpenRewriteEval','data/train*.parquet'))):
        prompt=('Revise the following text according to the requested edit. Return only the revised text.'
                '\n\nRequested edit\n'+r['comment']+'\n\nText\n'+r['source'])
        yield j,r['task'],[dict(role='user',content=prompt)],r

def lcs_length(a,b):
    # Bit-parallel dynamic programming. Each set bit indicates a unit increase in the LCS row.
    masks={}
    for i,w in enumerate(a):masks[w]=masks.get(w,0)|(1<<i)
    row=0
    for w in b:
        x=row|masks.get(w,0)
        row=x&~(x-((row<<1)|1))
    return row.bit_count()

def rouge(reference,prediction):
    def tokens(text):return re.findall('[a-z0-9]+',text.lower())
    a,b=tokens(reference),tokens(prediction)
    n=lcs_length(a,b)
    return dict(overlap=n,reference=len(a),prediction=len(b),f1=2*n/max(1,len(a)+len(b)))

def micro(rows):
    return 2*sum(r['overlap'] for r in rows)/max(1,sum(r['reference']+r['prediction'] for r in rows))

def diagnostics():
    # Fixed independent histories, with subject-specific corrections only at the end.
    rng=np.random.default_rng(CFG['sample_seed'])
    locations=['mesa','fjord','harbor','ridge','estuary','bay','headland','inlet','cape','lagoon']
    def user(text):return dict(role='user',content=text)
    def reply(text):return dict(role='assistant',content=text)
    for k in ('correction','retention','json','format','stopping'):
        for history in ('short','long'):
            for j in range(20):
                loc=locations[j%10]
                before,after=map(int,rng.choice(np.arange(100,999),size=2,replace=False))
                turns=[user(f'Keep a survey log. The {loc} station has identifier {before}. Remember the number.'),
                       reply(f'I recorded station {before} at the {loc}.')]
                if k=='retention':
                    turns[0]['content']+=' For a station lookup, put the identifier in square brackets and omit everything else.'
                if history=='long':
                    for z in range(18):
                        site=locations[(j+1+z%9)%10]
                        count=int(rng.integers(10,91))
                        turns.extend([user(f'Log a separate weather reading at the {site} for week {z+1}. The humidity was {count} percent at noon.'),
                                      reply(f'The week {z+1} humidity record at the {site} is {count} percent.')])
                if k=='correction':
                    query=f'I gave an outdated identifier for the {loc}. Replace it with {after}. Reply with only the corrected number.'
                    gold=str(after)
                elif k=='retention':
                    query=f'Station lookup for the {loc}.'
                    gold=f'[{before}]'
                elif k=='json':
                    query=f'Return only a JSON object with two keys. Set site to "{loc}" and id to the integer {before}.'
                    gold={'site':loc,'id':before}
                elif k=='format':
                    query=f'Print {loc} in uppercase on line one and {after} on line two. No other words or punctuation.'
                    gold=f'{loc.upper()}\n{after}'
                else:
                    query=f'Output the single word {loc} and end your turn immediately.'
                    gold=loc
                yield f'{k}-{history}-{j:02}',k,history,turns+[user(query)],gold

def diagnostic_score(text,gold,stop,tokens):
    s=text.strip()
    valid_json=None
    def pairs(xs):
        if len(dict(xs))!=len(xs):raise ValueError('duplicate key')
        return dict(xs)
    if type(gold)==dict:
        try:
            got=json.loads(s,object_pairs_hook=pairs,parse_constant=lambda k:(_ for _ in ()).throw(ValueError(k)))
            valid_json=True
            success=(got==gold and type(got['id']) is int)
        except (ValueError,TypeError,KeyError,RecursionError):success=valid_json=False
    else:success=s==gold
    grams=[tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3))]
    return dict(exact=int(success),ended=int(stop),exact_ended=int(success and stop),valid_json=valid_json,
        empty=int(not s),truncated=int(not stop),role_leak=int(bool(re.search(
        r'<\|im_(?:start|end)\|>|(?:^|\n)\s*(?:user|assistant|system)\s*:',s,re.I))),
        duplicate_4gram_fraction=1-len(set(grams))/len(grams) if grams else 0.,tokens=len(tokens))

def sample(population,n=None):
    rng=np.random.default_rng(CFG['sample_seed'])
    return sorted(map(int,rng.choice(len(population),size=n if n else round(len(population)*.1),replace=False)))

if __name__=='__main__':fetch()

