"""Verify every acceptance decision in the third-round 135M recovery sweep."""
from pathlib import Path
import math,sys
from scripts.follow import SMALL
from scripts.range_report import contrasts
from walshlm.queue import atomic,read,sha,ident

def accepted(d,kl):
    for k in ('before','trial'):
        value=d[k]
        residual,divergence=d[k+'_terms']
        if (not all(math.isfinite(x) and x>=0 for x in (value,residual,divergence))
                or not math.isclose(value,residual+kl*divergence,rel_tol=2e-7,abs_tol=1e-8)
                or (not kl and divergence!=0)):raise ValueError('term mismatch')
    if d['accepted']!=(d['trial']<d['before']):raise ValueError('objective check')
    return d['accepted']

def collect(key,partial=False):
    if key not in SMALL:raise ValueError(key)
    grid=Path('.local/grid')/key
    base=Path('results/dev/fitted')/key
    refs={m:read(Path('results/dev/initial')/key/(t+'.json')) for m,t in [('bf16','bf16'),('original','nv')]}
    blocked=read(Path('results/superseded.json'))
    rows={}
    def brief(score):return {k:score[k] for k in ['method','total','primary','generated_scores','artifact']}
    def load(rid):
        row=read(base/(rid+'.json'))
        if rid in blocked or row['method']!=rid or row['key']!=key or row['split']!='development':
            raise ValueError('invalid fit')
        return row
    for p in sorted((grid/'r3').glob('*.json')):
        entry=read(p)
        rid=entry['id']
        root=Path('.local/runs')/rid
        spec=read(root/'spec.json')
        if ident(spec)!=rid or sha(base/(rid+'.json'))!=entry['result_sha']:raise ValueError('fit record')
        cfg=spec['config']
        mode,window,kl=cfg['mode'],cfg['window'],cfg['kl']
        target=dict(job='multilayer',key=key,A=1,B=1,mix=1.,sweep='forward',seed=1729,
                    nonlinear=True,variant='default',passes=1,weighting='uniform',prose=False)
        if any(cfg[k]!=v for k,v in target.items()):raise ValueError('recipe')
        if entry['recipe']!=dict(mode=mode,window=window,kl=kl):raise ValueError('wrong grid')
        old=load(cfg['precursor'])
        new=load(rid)
        units=[read(f) for f in sorted(root.glob('u-*.json'))]
        receipt=read(root/'complete.json')
        if (len(units)!=30 or ident(units)!=receipt['manifest'] or
                receipt['result']['file_sha']!=new['artifact']):raise ValueError('manifest')
        trials=[u['metrics']['details']['recovery'] for u in units]
        selected=[i for i,t in enumerate(trials) if accepted(t,kl)]
        if not selected and old['artifact']!=new['artifact']:raise ValueError('no changes but different payload')
        index=mode,window,kl
        if index in rows:raise ValueError('duplicate')
        rows[index]=(new,dict(mode=mode,window=window,kl=kl,trials=trials,accepted=selected,fit=brief(new),
            precursor=brief(old),contrasts={'precursor':contrasts(new,old)}))
    plan={(m,i,k) for m in ['nv','pair','w2','w4'] for i,k in [(1,0.),(3,0.),(3,.1)]}
    if not set(rows)<=plan or (not partial and set(rows)!=plan):raise ValueError('incomplete panel')
    for (mode,window,kl),(new,row) in rows.items():
        cmp=rows.get(('nv',window,kl))
        if not cmp and partial:continue
        row['matched']=brief(cmp[0])
        for name,ctrl in dict(**refs,matched=cmp[0]).items():row['contrasts'][name]=contrasts(new,ctrl)
        print(mode,window,kl,len(row['accepted']),row['contrasts']['precursor']['primary']['gain'],flush=True)
    data=dict(key=key,split='development',rows=[row for new,row in rows.values()],partial=partial,
        comparisons='Relative perplexity and percentage points for agreement and true accuracy. Positive primary gain favors recovery.',
        references={k:brief(r) for k,r in refs.items()},script=sha(__file__))
    root=Path('.local') if partial else Path('results')
    atomic(root/('recovery-'+key+'.json'),data)
if __name__=='__main__':
    for key in SMALL:collect(key,'--partial' in sys.argv)
