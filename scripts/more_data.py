"""Protect the existing splits and construct long-context and 64x calibration extensions privately."""
from pathlib import Path
from collections import Counter,defaultdict,deque
import itertools,sys
import numpy as np
from transformers import AutoTokenizer
from scripts.base_data import test_docs,gather
from scripts.chat_data import source_data
from walshlm.split import Filter,protect,stable,file,rows,calibration_docs,partition
from walshlm.queue import atomic,read,sha
from walshlm.chat import render,dev_cases

def save(key,name,records,reject,seed=1729):
    root=Path('.local/variants') if seed==1729 else Path('.local/auxdraws')/str(seed)
    dest=root/key/(name+'.npy')
    dest.parent.mkdir(exist_ok=True,parents=True)
    data=np.concatenate([a for _,a in records])
    tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as f:np.save(f,data,allow_pickle=False)
    if dest.exists() and sha(dest)!=sha(tmp):raise ValueError('conflicting data')
    tmp.replace(dest)
    stats=dict(key=key,name=name,input_tokens=len(data),assistant=int(data[:,1].sum()),examples=len(records),
               sha256=sha(dest),removals=dict(reject),sources=dict(Counter(r['source'] for r,a in records)))
    if seed!=1729:stats['seed']=seed
    atomic(dest.with_suffix('.json'),dict(rows=[r for r,a in records],stats=stats))
    print(stats,flush=True)
    return stats

def add_selected(index,source,selected):
    entries={r['row']:r['sha'] for r in selected}
    for i,parts in source:
        if i not in entries:continue
        if entries.pop(i)!=stable('\n'.join(parts)):raise ValueError('source changed')
        index.add(parts)
        if not entries:break
    if entries:raise ValueError('missing selected data')

def protect_existing(key):
    chat=key.endswith('Instruct')
    index=Filter()
    protect(index)
    for _,_,turns,answer in dev_cases():index.add([m['content'] for m in turns]+[answer])
    if not chat:
        for r in rows(file('Salesforce/wikitext','wikitext-2-raw-v1/test*.parquet')):
            if r['text'].strip():index.add([r['text']])
    blocked=[]
    for p in sorted((Path('.local/splits')/key).glob('*.json')):
        meta=read(p)
        blocked.extend(meta['rows'])
        if p.name.startswith('cal-'):continue
        test=p.name.startswith('test-')
        if chat:
            src=source_data(meta['stats']['source'],'test' if test else 'train')
            add_selected(index,((i,[m['content'] for m in r['messages']]) for i,r in enumerate(rows(src))),meta['rows'])
        else:
            for d in {r['source'] for r in meta['rows']}:
                seq=test_docs(d) if test else calibration_docs(d)
                add_selected(index,((i,[t]) for i,_,t in seq),[r for r in meta['rows'] if r['source']==d])
    if len(blocked)!=len(set(r['origin'] for r in blocked)) or len(blocked)!=len(set(r['sha'] for r in blocked)):
        raise ValueError('duplicate draw')
    return index,{r['origin'] for r in blocked},{r['sha'] for r in blocked}

def build_base(key,tok,index,seen,hashes,seed=1729):
    reports=[]
    for name,length,count in [('long',4096,2),('extension',1024,86)]:
        data=[]
        removals=Counter()
        for d in (('wiki','python') if name=='long' else ('wiki','python','cosmo')):
            r,reject=gather(key,tok,index,seen,d,'cal',seed,{length:count})
            for e,_ in r:
                if e['sha'] in hashes:raise ValueError('duplicate document')
                hashes.add(e['sha'])
            data.append(r)
            removals.update(reject)
        merged=list(itertools.chain(*zip(*data)))
        reports.append(save(key,name,merged,removals,seed))
    from walshlm.data import calibration
    short=[(r,a) for r,a in calibration(key,seed,12288) if r['source'] in ('wiki','python')]
    assert sum(len(a) for r,a in short)==8192
    reports.append(save(key,'short',short,Counter(),seed))
    return reports

def build_chat(key,tok,index,seen,hashes,seed=1729):
    src='HuggingFaceTB/'+('smol-smoltalk' if '135M' in key else 'smoltalk')
    source=source_data(src,'train')
    rng=np.random.default_rng(seed)
    group={'long':[],'extension':[]}
    reject=Counter()
    n=Counter()
    limits={'long':24576,'extension':262144}
    candidates=enumerate(rows(source))
    buckets=defaultdict(deque)
    remaining=8192
    for i,r in candidates:
        turns=r['messages']
        parts=[m['content'] for m in turns]
        if not parts or not all(isinstance(s,str) and s.strip() for s in parts) or turns[-1]['role']!='assistant':continue
        if sum(map(len,parts))>16000:continue
        text=stable('\n'.join(parts))
        raw=r.get('prompt_id',text)
        origin=stable(str(raw))
        if text in hashes or origin in seen or partition(src,raw)==0:continue
        inp=sum(len(tok.encode(t['content'],add_special_tokens=False)) for t in turns if t['role']!='assistant')
        out=sum(len(tok.encode(t['content'],add_special_tokens=False)) for t in turns if t['role']=='assistant')
        key0=(r.get('source') or src,sum(t['role']=='assistant' for t in turns)>1,inp>=128,out>=128)
        buckets[key0].append((i,r,text,origin))
        remaining-=1
        if not remaining:break
    for bucket in buckets.values():rng.shuffle(bucket)
    order=list(buckets)
    rng.shuffle(order)
    while any(n[k]<v for k,v in limits.items()):
        if not order:raise RuntimeError('insufficient conversations')
        cell=order.pop(0)
        i,r,text,origin=buckets[cell].popleft()
        if buckets[cell]:order.append(cell)
        if origin in seen or text in hashes:continue
        turns=r['messages']
        parts=[m['content'] for m in turns]
        reason=index.reason(parts)
        if reason:
            reject[reason]+=1
            continue
        try:d=render(tok,turns)
        except ValueError:
            reject['template']+=1
            continue
        if len(d.ids)>4096 or not d.assistant.any():continue
        name='long' if len(d.ids)>1024 else 'extension'
        if n[name]>=limits[name]:continue
        seen.add(origin)
        hashes.add(text)
        n[name]+=len(d.ids)
        group[name].append((dict(source=r.get('source') or src,row=i,sha=text,origin=origin,tokens=len(d.ids),
            assistant=int(d.assistant.sum()),turns=int(d.ends.sum())),
            np.stack([d.ids,d.assistant,d.starts,d.ends],1).astype('i')))
    return [save(key,k,v,reject,seed) for k,v in group.items()]

def run(key):
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    index,seen,hashes=protect_existing(key)
    print(key,'all current sets protected',len(seen),flush=True)
    report=(build_chat if key.endswith('Instruct') else build_base)(key,tok,index,seen,hashes)
    atomic(Path('results')/('additional-'+key+'.json'),dict(splits=report,prior_unique=len(seen)-sum(r['examples'] for r in report if r['name']!='short')))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
