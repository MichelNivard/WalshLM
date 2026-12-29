"""Trace top-token differences on the authored release checks across the two CPU stacks."""
from pathlib import Path
import sys,torch
from release.verify import tokenizer,inputs,token_hash,make_teacher,CASES
from walshlm.queue import atomic,read,sha,ident
from scripts.audit_public import require
from evaluation.freeze import KEYS

ROOT=Path('.local/golden-environments')
STUDY='2.9.1+rocm6.4'
PILOT='2.8.0+cpu'

def run(key,action):
    folder=Path('.local/models')/key
    name=key+'.json'
    if action=='generate':
        dest=ROOT/str(torch.__version__)/name
        if not dest.exists():make_teacher(key,folder,dest)
        print(key,torch.__version__,sha(dest))
        return
    require(action=='compare','command')
    tok=tokenizer(folder)
    a,b=[ROOT/v/name for v in (PILOT,STUDY)]
    docs=[read(p) for p in (a,b)]
    for d in docs:
        require(d['key']==key and d['cases']==ident(CASES) and
            d['source']==read(Path('results')/('source-'+name))['sha256']['model.safetensors'],'source')
    checks=[]
    for (x,m),u,v in zip(inputs(tok,key.endswith('Instruct')),docs[0]['rows'],docs[1]['rows'],strict=True):
        require(token_hash(x,m)==u['input']==v['input'] and len(x)==len(u['top'])==len(v['top']),'tokens')
        flips=[i for i,(l,r) in enumerate(zip(u['top'],v['top'],strict=True)) if l!=r]
        scored=[i for i in flips if i+1<len(m) and m[i+1]]
        checks.append(dict(input=u['input'],positions=len(x),targets=int(m[1:].sum()),changed=flips,scored=scored))
    totals=dict(positions=sum(x['positions'] for x in checks),targets=sum(x['targets'] for x in checks),
        changed=sum(len(x['changed']) for x in checks),scored=sum(len(x['scored']) for x in checks))
    print(key,totals,flush=True)
    return dict(cpu_threads=2,inputs=ident(CASES),stacks={PILOT:sha(a),STUDY:sha(b)},items=checks,totals=totals)

if __name__=='__main__':
    torch.set_num_threads(2)
    reports={k:run(k,sys.argv[1]) for k in KEYS[-2:]}
    if sys.argv[1]=='compare':atomic(Path('results/fixture-environments.json'),reports)
