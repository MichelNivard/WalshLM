"""Generate token-only private chat splits. Keep full turns and separate role masks."""
from collections import defaultdict, Counter, deque
import itertools,json,sys,tempfile
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from walshlm.split import ROOT,PINS,Filter,protect,stable,partition,file,rows,atomic,sha
from walshlm.chat import render,dev_cases

def source_data(key,split):
    if key.endswith('ultrachat_200k'): path=file(key,'data/test_sft*.parquet')
    else: path=file(key,('data/all/' if key.endswith('/smoltalk') else 'data/')+split+'*.parquet')
    return path

def build(key,tokenizer,source,split,index,seed,goal,skip):
    path=source_data(source, 'test' if split=='test' else 'train')
    data=[]
    rejects=Counter()
    for i,r in enumerate(rows(path)):
        if split=='cal' and i<[1729,3253,5051].index(seed)*24000: continue
        turns=r['messages']
        if not turns or turns[-1]['role']!='assistant': continue
        parts=[m['content'] for m in turns]
        if not all(isinstance(s,str) and s.strip() for s in parts):continue
        origin=r.get('prompt_id',stable('\n'.join(parts)))
        if split!='test' and (partition(source,origin)==0)!=(split=='dev'):continue
        if origin in skip:continue
        if sum(map(len,parts))>16000:continue
        data.append((i,r.get('source') or source,turns,origin))
        if len(data)==(2400 if split=='test' else 1500 if split=='dev' else 8000):break
    rng=np.random.default_rng(seed)
    buckets=defaultdict(deque)
    for pos in rng.permutation(len(data)):
        i,src,turns,origin=data[pos]
        inp=sum(len(tokenizer.encode(m['content'],add_special_tokens=False)) for m in turns if m['role']!='assistant')
        out=sum(len(tokenizer.encode(m['content'],add_special_tokens=False)) for m in turns if m['role']=='assistant')
        buckets[(src,sum(m['role']=='assistant' for m in turns)>1,inp>=128,out>=128)].append(pos)
    order=list(buckets)
    rng.shuffle(order)
    selected=[]
    supervised=total=0
    while order:
        bucket=order.pop(0)
        pos=buckets[bucket].popleft()
        if buckets[bucket]: order.append(bucket)
        i,src,turns,origin=data[pos]
        parts=[m['content'] for m in turns]
        reason=index.reason(parts)
        if reason:
            rejects[reason]+=1
            continue
        try:d=render(tokenizer,turns)
        except ValueError as exc:
            rejects[str(exc)]+=1
            continue
        if len(d.ids)>8192 or (split=='cal' and len(d.ids)>1024) or not d.assistant.any():
            rejects['length']+=1
            continue
        if split!='cal':index.add(parts)
        skip.add(origin)
        total+=len(d.ids)
        supervised+=int(d.assistant.sum())
        selected.append((dict(row=i,origin=stable(str(origin)),source=src,sha=stable('\n'.join(parts)),tokens=len(d.ids),
                              assistant=int(d.assistant.sum()),turns=int(d.ends.sum())),
                         np.stack([d.ids,d.assistant,d.starts,d.ends],1).astype('i')))
        if (split=='test' and supervised>=goal) or (split=='cal' and total>=goal) or (split=='dev' and len(selected)>=goal):break
    else:raise ValueError((key,split,len(data),rejects,len(selected),total,supervised))
    name=f"{split}-{source.split('/')[-1]}-{seed}"
    folder=Path('.local/splits')/key
    folder.mkdir(exist_ok=True,parents=True)
    stats=dict(set=name,key=key,source=source,revision=PINS[source]['sha'],file=path.name,input_sha=sha(path),
               input_tokens=total,assistant_tokens=supervised,examples=len(selected),removals=dict(rejects),
               sources=dict(Counter(m['source'] for m,a in selected)))
    dest=folder/(name+'.npy')
    temp=folder/(name+'.pending')
    with temp.open('wb') as f:np.save(f,np.concatenate([a for m,a in selected]),allow_pickle=False)
    stats['sha256']=sha(temp)
    if dest.exists() and sha(dest)!=stats['sha256']: raise ValueError('input changed, isolate new split')
    temp.replace(dest)
    atomic(folder/(name+'.json'),dict(stats=stats,rows=[m for m,a in selected]))
    print(name,len(selected),total,supervised,dict(rejects),flush=True)
    return stats

def main(key):
    source='HuggingFaceTB/'+('smol-smoltalk' if '135M' in key else 'smoltalk')
    tokenizer=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    index=Filter()
    protected=protect(index)
    for _,_,turns,answer in dev_cases():index.add([m['content'] for m in turns]+[answer])
    print('protected',protected,flush=True)
    skip=set()
    report=[]
    for src in (source,'HuggingFaceH4/ultrachat_200k'):
        report.append(build(key,tokenizer,src,'test',index,104729,125000,skip))
    report.append(build(key,tokenizer,source,'dev',index,9377,128,skip))
    for seed in ([1729,3253,5051] if '135M' in key else [1729,3253]):
        report.append(build(key,tokenizer,source,'cal',index,seed,262144,skip))
    atomic(Path('results')/f'split-{key}.json',dict(protected=protected,splits=report))

if __name__=='__main__':main(sys.argv[1])
