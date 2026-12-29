"""Private source readers and pre-tokenization decontamination. No metric computation."""
import hashlib, gzip, json, os, re, unicodedata, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import pyarrow.parquet as pq
import numpy as np
from .queue import read,sha,atomic

ROOT=Path('.local/data')
PINS=read(Path('configs/inputs.json'))
def file(key,pattern):
    found=list((ROOT/key/PINS[key]['sha']).glob(pattern))
    if len(found)!=1: raise FileNotFoundError((key,pattern,found))
    return found[0]

def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()

def stable(s): return hashlib.sha256(s.encode()).hexdigest()
def partition(domain,key):
    return int(stable(domain+'\n'+str(key))[:16],16)%10

def words(s):
    return tuple(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold()))

def grams(w,size):
    return {hash(w[i:i+size]) for i in range(len(w)-size+1)}

class Filter:
    """Process-local hashed shingles. Rebuild the index every pass, never serialize salted hashes."""
    def __init__(self):
        self.exact=set()
        self.ten=set()
        self.near=defaultdict(list)
        self.sets=[]
        self.tally=Counter()
    def features(self,parts):
        strings=[words(x) for x in parts]
        total=sum(strings,())
        if len(strings)>1: strings.append(total)
        hashes={hash(x) for x in strings if x}
        tens=grams(total,10)
        five=[grams(w,5) for w in strings if len(w)>=5]
        return hashes,tens,five
    def add(self,parts):
        hashes,tens,sets=self.features(parts)
        self.exact.update(hashes)
        self.ten.update(tens)
        for v in sets:
            # At J>=0.8 the intersection includes at least ceil(.8*len(v))
            # members of v. Index a prefix long enough to guarantee a hit.
            k=len(self.sets)
            self.sets.append(v)
            for h in sorted(v)[:len(v)//5+1]:self.near[h].append(k)
    def reason(self,parts):
        hashes,tens,sets=self.features(parts)
        if hashes & self.exact:return 'exact'
        if not tens.isdisjoint(self.ten):return '10gram'
        for v in sets:
            possible=set(i for h in v for i in self.near.get(h,()))
            for i in possible:
                u=self.sets[i]
                if max(len(v),len(u))*4>5*min(len(v),len(u)):continue
                if len(u&v)*5>=4*len(u|v):return 'near'
        return None

def protect(index):
    counts={}
    def add(task,parts):
        index.add([s for s in parts if isinstance(s,str) and s.strip()])
        counts[task]=counts.get(task,0)+1
    for dataset,patterns in {
        'allenai/ai2_arc':['ARC-Easy/test*.parquet','ARC-Challenge/test*.parquet'],
        'allenai/openbookqa':['main/test*.parquet'],
        'tau/commonsense_qa':['data/validation*.parquet'],
        'TIGER-Lab/MMLU-Pro':['data/test*.parquet'],
        'mandarjoshi/trivia_qa':['rc.nocontext/validation*.parquet'],
        'openai/gsm8k':['main/test*.parquet','main/train*.parquet'],
        'gabrielmbmb/OpenRewriteEval':['data/train*.parquet'],
        'HuggingFaceH4/mt_bench_prompts':['data/train*.parquet'],
    }.items():
        for pat in patterns:
            for r in rows(file(dataset,pat)):
                if 'choices' in r: parts=[r.get('question',r.get('question_stem')),*r['choices']['text']]
                elif 'options' in r: parts=[r['question'],*r['options'],r['cot_content']]
                elif 'source' in r: parts=[r['source'],r['target'],r['comment']]
                elif 'prompt' in r: parts=r['prompt']+(r['reference'] or [])
                else: parts=[r['question'],r['answer']['value'] if type(r['answer']) is dict else r['answer']]
                add(dataset,parts)
    hs=ROOT/'Rowan/hellaswag/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet'
    if sha(hs)!='899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd': raise ValueError('HellaSwag source')
    for r in rows(hs): add('hellaswag',[r['ctx'],*r['endings']])
    for name,key in [('winogrande','winogrande_1.1/dev.jsonl'),('piqa','physicaliqa-train-dev/dev.jsonl')]:
        with zipfile.ZipFile(ROOT/f'upstream/{name}.zip') as z:
            for line in z.open(key):
                r=json.loads(line)
                add(name,[r[k] for k in ('sentence','option1','option2','goal','sol1','sol2') if k in r])
    for line in file('google/IFEval','*.jsonl').open():add('ifeval',[json.loads(line)['prompt']])
    for p in sorted((ROOT/'lighteval/big_bench_hard'/PINS['lighteval/big_bench_hard']['sha']/'data').glob('*.json')):
        for x in read(p)['examples']:add('bbh',[x['input'],x['target']])
    if counts.get('bbh',0)<6000:raise ValueError('BBH missing')
    return counts

def calibration_docs(domain):
    if domain=='python':
        repo=ROOT/'python-edu'
        meta=next(pq.ParquetFile(file('HuggingFaceTB/smollm-corpus','python-edu/*.parquet')).iter_batches(batch_size=40000)).to_pylist()
        for i,key,h in read(repo/'manifest.json'):
            if not h: continue
            if sha(repo/key)!=h: raise ValueError('changed Python sample')
            yield i,meta[i]['repo_name'],(repo/key).read_text(errors='replace')
    elif domain=='wiki':
        source=file('Salesforce/wikitext','wikitext-103-raw-v1/train*.parquet')
        group=[]
        for i,r in enumerate(rows(source)):
            x=r['text']
            if re.match(r'^\s*= [^=].*? =\s*$',x):
                if group: yield start,group[0].strip(), '\n\n'.join(group)
                start=i
                group=[x]
            elif group:group.append(x)
        if group:yield start,group[0].strip(),'\n\n'.join(group)
    elif domain=='cosmo':
        for i,r in enumerate(rows(file('HuggingFaceTB/smollm-corpus','cosmopedia-v2/*.parquet'))):
            yield i,r.get('seed_sample_id') or r.get('prompt') or stable(r['text']),r['text']
    else: raise ValueError(domain)
