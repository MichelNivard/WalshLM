"""Audit eligible development candidates and their matched controls without touching test scores."""
from pathlib import Path
import sys
import numpy as np
from walshlm.queue import read,sha,ident,atomic
from walshlm.ranking import responses,effect,choose,frontier
from evaluation.freeze import treatment,KEYS,RATES

RATE={'w4':'4.5','pair':'3','w2':'2.5','d4x':'2.5','d4':'2.5','nv':'nv'}

def signature(cfg):
    sig=treatment(cfg)
    del sig['seed']
    return dict(**sig,mode=cfg['mode'],keep=126 if cfg['mode']=='nv' else cfg['keep'])

def counterpart(sig):return dict(sig,mode='nv',keep=126)
def rate(sig):return RATE[sig['mode'].split('-')[0]]

def gather(key):
    if key not in KEYS:raise ValueError(key)
    src=read(Path('results')/('source-'+key+'.json'))
    budgets=dict(zip(RATES,src['budget_bytes'],strict=True),nv=src['budget_bytes'][0])
    skip=read(Path('results/superseded.json'))
    entries={}
    for path in sorted((Path('.local/grid')/key).glob('*/*.json')):
        row=read(path)
        rid=row['id']
        if rid in skip:continue
        root=Path('.local/runs')/rid
        f=Path('results/dev/fitted')/key/(rid+'.json')
        spec=read(root/'spec.json')
        cfg=spec['config']
        summary=read(root/'complete.json')['result']
        score=read(f)
        if (ident(spec)!=rid or cfg['key']!=key or cfg['revision']!=src['revision'] or
            score['key']!=key or score['split']!='development' or score['method']!=rid or
            score['artifact']!=summary['file_sha'] or sha(f)!=row['result_sha'] or
            summary['layers']!=src['layers']):raise ValueError('incompatible development row '+rid)
        sig=signature(cfg)
        sid=ident(sig)
        seed=cfg['seed']
        b=summary['projection_bytes']
        entry=entries.setdefault(sid,dict(method=sig,rate=rate(sig),bytes=b,eligible=b<=budgets[rate(sig)],
            runs={},scores={},stages=[]))
        if b!=entry['bytes']:raise ValueError('inconsistent size')
        if seed in entry['runs']:
            existing=entry['scores'][seed]
            if existing['artifact']!=score['artifact'] or existing['total']!=score['total']:
                raise ValueError('multiple fits for one method and draw '+rid)
            if entry['runs'][seed]<rid:continue
        entry['runs'][seed]=rid
        entry['scores'][seed]=score
        entry['stages'].append(path.parent.name)
    return entries

def rank(panel,chat,seeds,latency=None):
    if not panel:return None
    if not all(set(seeds)<=set(e['runs']) for e in panel.values()):raise ValueError('missing draw')
    by={sid:{seed:e['scores'][seed] for seed in seeds} for sid,e in panel.items()}
    storage={sid:e['bytes'] for sid,e in panel.items()}
    speed={sid:latency[sid] if latency is not None else 0. for sid in by}
    result=choose(by,speed,storage)
    if latency is not None:result['frontier']=frontier(by,speed)
    result['latency_used']=latency is not None
    result['ordered_by_mean']=sorted(by,key=lambda s:(
        (-1 if chat else 1)*np.mean([d['primary'] for d in by[s].values()]),s))
    return result

def preview(key):
    entries=gather(key)
    chat=key.endswith('Instruct')
    references={m:read(Path('results/dev/initial')/key/(m+'.json')) for m in ['bf16','nv']}
    def extract(r):return {k:r[k] for k in ('method','primary','total','generated_scores')}
    out=dict(key=key,draft=True,selection_split='development',references={m:extract(x) for m,x in references.items()},
             ranks={},candidates={})
    for sid,e in entries.items():
        sig=e['method']
        ctrl=ident(counterpart(sig))
        matches=entries.get(ctrl,{}).get('runs',{})
        out['candidates'][sid]=dict(method=sig,eligible=e['eligible'],rate=e['rate'],projection_bytes=e['bytes'],
            stages=e['stages'],draws={k:extract(v) for k,v in e['scores'].items()},matched=ctrl,
            controls=matches,missing=sorted(set(e['runs'])-set(matches)))
    for r in ['nv',*RATES]:
        pool={s:e for s,e in entries.items() if e['rate']==r and e['eligible'] and 1729 in e['runs']}
        if not pool:continue
        result=rank(pool,chat,[1729])
        out['ranks'][r]=result
        w=pool[result['selected']]
        print(key,r,len(pool),'current',w['runs'][1729][:9],'nll pick',pool[result['nll_leader']]['runs'][1729][:9],
            'within SE',len(result['within_se']),'unmatched',sum(1729 not in entries.get(ident(counterpart(e['method'])),{}).get('runs',{}) for e in pool.values()),flush=True)
    atomic(Path('.local/provisional')/(key+'.json'),out)

if __name__=='__main__':
    for key in sys.argv[1:] or KEYS:preview(key)
