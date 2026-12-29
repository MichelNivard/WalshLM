"""Replace only rows rejected by the supplementary official MT reference screen. Preserve originals."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from transformers import AutoTokenizer
import sys,os,gc
from walshlm.queue import atomic,read,sha,ident
from walshlm.chat import render
from walshlm.split import rows,stable,partition,Filter
from walshlm.data import split
from walshlm.variants import private
from scripts.chat_data import source_data
from scripts.more_data import protect_existing
from evaluation.auxiliary import mt_panel,diagnostics

def supplement(index):
    for _,_,q,r in mt_panel():
        index.add(q)
        if r:index.add(r)
    for _,_,_,messages,_ in diagnostics():index.add([m['content'] for m in messages])

def rebuild(key):
    source='HuggingFaceTB/'+('smol-smoltalk' if '135M' in key else 'smoltalk')
    path=source_data(source,'train')
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    guard,seen,hashes=protect_existing(key)
    extra=Filter()
    supplement(extra)
    supplement(guard)
    datasets={}
    for p in sorted((Path('.local/splits')/key).glob('cal-*.npy')):datasets[p.stem]=split(key,p.stem)
    for p in sorted((Path('.local/variants')/key).glob('*.npy')):
        ds=list(private(key,p.stem))
        for r,v in ds:
            seen.add(r['origin'])
            hashes.add(r['sha'])
        if p.stem=='extension':datasets[p.stem]=ds
    lookup={}
    replacements={}
    def cell(messages):
        size=lambda flag:sum(len(tok.encode(t['content'],add_special_tokens=False)) for t in messages if (t['role']=='assistant')==flag)
        return (sum(t['role']=='assistant' for t in messages)>1,size(False)>=128,size(True)>=128)
    for name,ds in datasets.items():
        for j,(r,v) in enumerate(ds):
            if r['row'] in lookup:raise ValueError('duplicate index')
            lookup[r['row']]=(name,j,r)
    considered=Counter()
    for i,raw in enumerate(rows(path)):
        if i not in lookup:continue
        name,j,r=lookup.pop(i)
        parts=[m['content'] for m in raw['messages']]
        if stable('\n'.join(parts))!=r['sha']:raise ValueError('source version')
        reason=extra.reason(parts)
        if reason:replacements[name,j]=dict(reason=reason,cell=cell(raw['messages']),original=r)
        if not lookup:break
    if lookup:raise ValueError('missing rows')
    print(key,'full text removals',sorted(replacements),flush=True)
    expected={(name[len(key)+1:],j) for name,j,kind,reason in read(Path('.local/extra-overlap.json')) if name.startswith(key+'-')}
    if not expected.issubset(replacements):raise ValueError('check token and raw differences')
    unfilled=set(replacements)
    for i,raw in enumerate(rows(path)):
        if not unfilled:break
        if i<72000:continue
        src=raw.get('source') or source
        options=sorted(t for t in unfilled if replacements[t]['original']['source']==src)
        if not options:continue
        messages=raw['messages']
        if not messages or messages[-1]['role']!='assistant':continue
        parts=[m['content'] for m in messages]
        if not all(isinstance(s,str) and s.strip() for s in parts) or sum(map(len,parts))>16000:continue
        h=stable('\n'.join(parts))
        origin=raw.get('prompt_id',h)
        o=stable(str(origin))
        if o in seen or h in hashes or partition(source,origin)==0:continue
        reason=guard.reason(parts)
        if reason:
            considered[reason]+=1
            continue
        bucket=cell(messages)
        options=[t for t in options if replacements[t]['cell']==bucket]
        if not options:continue
        try:d=render(tok,messages)
        except ValueError:continue
        if len(d.ids)>1024 or not d.assistant.any():continue
        options=[t for t in options if replacements[t]['original']['tokens']<=len(d.ids)]
        if not options:continue
        target=max(options,key=lambda t:replacements[t]['original']['tokens'])
        seen.add(o)
        hashes.add(h)
        unfilled.remove(target)
        q=dict(source=src,row=i,sha=h,origin=o,tokens=len(d.ids),assistant=int(d.assistant.sum()),turns=int(d.ends.sum()))
        data=np.stack([d.ids,d.assistant,d.starts,d.ends],1).astype('i')
        datasets[target[0]][target[1]]=(q,data)
    if unfilled:raise ValueError(('need additional source rows',sorted(unfilled)))
    root=Path('.local/clean')/key
    root.mkdir(exist_ok=True,parents=True)
    reports=[]
    for name,ds in datasets.items():
        changed=[j for n,j in replacements if name==n]
        if not changed:continue
        path=root/(name+'.npy')
        x=np.concatenate([v for r,v in ds])
        if len(x)<262144:raise ValueError('insufficient replacement tokens')
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:np.save(f,x,allow_pickle=False)
        if path.exists() and sha(path)!=sha(tmp):raise ValueError('changed data')
        tmp.replace(path)
        unchanged=sum(r['tokens'] for r,v in ds[:min(changed)])
        before=Path('.local')/('variants' if name=='extension' else 'splits')/key/(name+'.npy')
        if not np.array_equal(np.load(before,allow_pickle=False)[:unchanged],x[:unchanged]):raise ValueError('changed prefix')
        stats=dict(key=key,name=name,sha256=sha(path),original=sha(before),examples=len(ds),
            tokens=len(x),assistant=int(x[:,1].sum()),first_changed_offset=unchanged,
            removals=dict(Counter(replacements[name,j]['reason'] for j in changed)),
            replacement_strata='same source, turn count bin, prompt length bin and response length bin')
        atomic(path.with_suffix('.json'),dict(rows=[r for r,v in ds],stats=stats))
        reports.append(stats)
    atomic(Path('results')/('clean-'+key+'.json'),dict(key=key,rows=sum(map(len,datasets.values())),
           filters=sha('configs/chat-eval.json'),code=sha(__file__),replacements=len(replacements),reports=reports,
           rejected_candidates=dict(considered)))
    print(key,'clean',len(replacements),flush=True)

if __name__=='__main__':
    for key in sys.argv[1:]:
        rebuild(key)
        gc.collect()

