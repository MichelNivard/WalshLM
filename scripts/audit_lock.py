"""Verify the frozen comparison using public files and the Python standard library."""
from pathlib import Path
import re
from scripts.audit_public import cost,read,require,digest
from scripts.quality_tables import ident,KEYS,MANDATORY

ROOT=Path('results')
LOCK=Path('configs/locked.json')
POLICY={'PROTOCOL.md','configs/inputs.json','configs/judge.json','configs/chat-eval.json',
        'results/superseded.json','results/extra-clean.json','results/prompt-check.json','results/task-preflight.json'}
RATES=('4.5','3','2.5')
def sha256(s):return bool(re.fullmatch('[a-f0-9]{64}',s))

def splits(key,files):
    chat=key.endswith('Instruct')
    panel=read(ROOT/('split-'+key+'.json'))
    seen={r['set']:r for r in panel['splits'] if r['set'].startswith('test-')}
    require(files.keys()==seen.keys() and len(seen)==2,'test partitions')
    report=ROOT/'split-reproduction.json'
    if report.exists():index=read(report)['arrays']['splits']['digests']
    n=0
    for name,row in seen.items():
        first=files[name]
        require(row['key']==key and row['sha256']==first['tokens'] and sha256(first['index']),'test tokens')
        if report.exists():
            require(dict(npy=first['tokens'],json=first['index']) in index,'independent split regeneration')
        n+=row['assistant_tokens' if chat else 'targets']
    require(n>=(250000 if chat else 1000000),'target count')
    return n

def initial(key,board,src):
    methods=board['methods']
    ref=methods['bf16']
    nv=methods['original']
    folder=ROOT/'dev'/'initial'/key
    require(ref['kind']=='bf16' and ref['revision']==src['revision'],'teacher')
    require(nv['kind']=='original' and nv['mode']=='nv','original')
    require(ref['hashes']['model.safetensors']==src['sha256']['model.safetensors']
            ==read(folder/'bf16.json')['artifact'],'teacher hash')
    require(nv['hashes']['packed.safetensors']==read(folder/'nv.json')['artifact'],'original hash')
    assets=dict(ref['hashes'])
    del assets['model.safetensors']
    require({'config.json','tokenizer.json','tokenizer_config.json','generation_config.json'}<=assets.keys(),
            'missing metadata')
    require(assets['tokenizer.json']==src['tokenizer_sha'],'tokenizer')
    for label,m in methods.items():
        require(all(sha256(h) for h in m['hashes'].values()),'file digest')
        require(m['projection_bytes']==cost(src,m.get('mode','bf16')),'projection payload')
        if label=='bf16':continue
        side=dict(m['hashes'])
        del side['packed.safetensors'],side['walshlm.json']
        require(side==assets,'metadata mismatch')

def fit(key,label,m,d,registry):
    e=d['methods'][label]
    sid=e['signature_id']
    sig=e['signature']
    observed=dict(m['treatment'])
    require(m['kind']=='fit' and m['seed']==observed.pop('seed')==1729,'release draw')
    require(dict(observed,mode=m['mode'],keep=m['keep'])==sig and ident(sig)==sid,'signature')
    require(m['run']==e['runs']['1729'] and m['projection_bytes']==e['projection_bytes'],'release file')
    require(e['runs'].keys()==set(map(str,d['seeds'])),'draw coverage')
    for seed,rid in e['runs'].items():
        r=registry[rid]
        trial=d['replicates'][sid]['trials'][seed]
        require(not r['superseded'] and r['config']['key']==key and r['config']['seed']==int(seed),'ineligible fit')
        require(rid==trial['run'] and r['artifact_sha256']==trial['artifact'],'decision and registry')
        if seed=='1729':require(m['hashes']['packed.safetensors']==trial['artifact'],'packed digest')
    if m['mode']=='nv':
        require(m['keep']==126 and label.startswith(('matched','strongest')),'control treatment')
        return
    rate=label.removeprefix('nll-')
    require(rate in RATES and m['mode'].split('-')[0]==dict(zip(RATES,['w4','pair','w2']))[rate],
            'rate and layout')
    choice=d['selection'][rate]
    if label.startswith('nll-'):winner=choice['nll_leader']
    else:
        require(not sig['prose'],'prose release')
        winner=(choice['dialogue'] if key.endswith('Instruct') else choice)['selected']
    require(sid==winner and e['match'].startswith('matched'),'choice or match')
    control=d['methods'][e['match']]
    require(control['signature']==dict(sig,mode='nv',keep=126),'control pairing')

def board(key,b,registry):
    methods=b['methods']
    path=ROOT/'choices'/(key+'.json')
    d=read(path)
    require(b['decision']==digest(path) and d['checkpoint']==key and d['split']=='development','decision')
    require(d['policy']==digest('PROTOCOL.md') and d['release_seed']==1729,'protocol')
    require(d['seeds']==([1729,3253,5051] if '135M' in key else [1729,3253]),'repeat policy')
    require(set(MANDATORY)<=methods.keys()==d['methods'].keys()|{'bf16','original'},'coverage')
    require(d['methods']['strongest']['signature_id']==d['selection']['nv']['selected'],'NVFP4 leader')
    src=read(ROOT/('source-'+key+'.json'))
    initial(key,b,src)
    for label,e in methods.items():
        if label not in ('bf16','original'):fit(key,label,e,d,registry)
    for r,limit in zip(RATES,src['budget_bytes'],strict=True):
        require(methods[r]['projection_bytes']<=limit,'over budget')
        if key.endswith('Instruct'):
            leader=d['selection'][r]['nll_leader']
            require(d['methods'].get('nll-'+r,d['methods'][r])['signature_id']==leader,'NLL comparator')
    n=splits(key,b['splits'])
    unique={ident(m) for m in methods.values()}
    print(key,len(methods),'labels,',len(unique),'distinct entries,',n,'primary targets')

def audit():
    lock=read(LOCK)
    require(lock['release_seed']==1729 and lock['boards'].keys()==set(KEYS),'incomplete lock')
    require(lock['policy'].keys()==POLICY and all(digest(k)==v for k,v in lock['policy'].items()),'policy digests')
    registry=read(ROOT/'registry.json')
    for k,b in lock['boards'].items():board(k,b,registry)
    print('frozen study',ident(lock))

if __name__=='__main__':audit()
