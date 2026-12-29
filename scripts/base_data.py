"""Private plain-text split construction and integrity checks."""
import itertools,json,re,gzip,sys
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from transformers import AutoTokenizer
from walshlm.split import ROOT,PINS,Filter,protect,stable,partition,file,rows,atomic,sha,calibration_docs

def test_docs(domain):
    if domain=='c4':
        with gzip.open(file('allenai/c4','en/*.gz'),'rt') as f:
            for i,line in enumerate(f):
                r=json.loads(line)
                yield i,urlparse(r['url']).netloc,r['text']
    else:
        for i,r in enumerate(rows(file('codeparrot/github-code-clean','data/*.parquet'))):
            yield i,r['repo_name'],r['code']

def window(tok,text,context,rng):
    tokens=tok.encode(text,add_special_tokens=False,verbose=False)
    if len(tokens)<context:return None
    start=int(rng.integers(len(tokens)-context+1))
    v=np.zeros((context,4),dtype='i')
    v[:,0]=tokens[start:start+context]
    return start,v

def save(key,name,records,rejects):
    root=Path('.local/splits')/key
    root.mkdir(exist_ok=True,parents=True)
    data=root/(name+'.npy')
    temp=root/(name+'.pending')
    matrix=np.concatenate([a for r,a in records])
    with temp.open('wb') as f:np.save(f,matrix,allow_pickle=False)
    if data.exists() and sha(data)!=sha(temp): raise ValueError(f'changed {name}')
    temp.replace(data)
    meta=[r for r,a in records]
    stats=dict(set=name,key=key,sha256=sha(data),docs=len(records),tokens=len(matrix),
               targets=len(matrix)-len(records),removals=dict(rejects),counts=dict(Counter(r['source'] for r in meta)))
    atomic(root/(name+'.json'),dict(stats=stats,rows=meta))
    print(name,len(records),len(matrix),stats['counts'],dict(rejects),flush=True)
    return stats

def gather(key,tok,index,seen,domain,split,seed,counts):
    test=split=='test'
    docs=test_docs(domain) if test else calibration_docs(domain)
    rng=np.random.default_rng(seed)
    rejected=Counter()
    result=[]
    dims=[n for n,amount in counts.items() for _ in range(amount)]
    rng.shuffle(dims)
    # Shuffle within pages of candidate documents before consuming members.
    def shuffled():
        while True:
            batch=list(itertools.islice(docs,1024))
            if not batch: return
            rng.shuffle(batch)
            yield from batch
    for i,origin,text in shuffled():
        if not text or not origin:continue
        origin=stable(domain+'\n'+str(origin))
        if not test and (int(origin[:16],16)%10==0)!=(split=='dev'):continue
        if origin in seen:continue
        ctx=dims[-1]
        if len(text)<ctx or len(text)>150000:continue
        match=index.reason([text])
        if match:
            rejected[match]+=1
            continue
        w=window(tok,text,ctx,rng)
        if w is None:
            rejected['short']+=1
            continue
        start,ids=w
        if split!='cal':index.add([text])
        seen.add(origin)
        result.append((dict(row=i,origin=origin,sha=stable(text),source=domain,start=start,tokens=ctx),ids))
        dims.pop()
        if not dims: return result,rejected
    raise ValueError((domain,split,seed,len(result),rejected))

def main(key):
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    index=Filter()
    counts=protect(index)
    wt=file('Salesforce/wikitext','wikitext-2-raw-v1/test*.parquet')
    for r in rows(wt):
        if r['text'].strip():index.add([r['text']])
    print('protected',counts,flush=True)
    seen=set()
    report=[]
    for d in ['c4','github']:
        data,rejects=gather(key,tok,index,seen,d,'test',104729,{1024:164,2048:82,4096:41})
        report.append(save(key,'test-'+d+'-104729',data,rejects))
    for seed in [9377,1729,3253,5051]:
        split='dev' if seed==9377 else 'cal'
        out=[]
        rejections=Counter()
        for d in ['wiki','python','cosmo']:
            data,rejects=gather(key,tok,index,seen,d,split,seed,{1024:32 if split=='dev' else 86})
            out.append(data)
            rejections.update(rejects)
        report.append(save(key,split+'-base-'+str(seed),list(itertools.chain(*zip(*out))),rejections))
    atomic(Path('results')/f'split-{key}.json',dict(protected=counts,splits=report))

if __name__=='__main__':main(sys.argv[1])
