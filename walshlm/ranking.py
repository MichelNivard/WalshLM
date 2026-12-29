"""Paired development selections. All methods use identical draw IDs and matched examples."""
from collections import defaultdict
import numpy as np

def responses(record):
    if record['split']!='development':raise ValueError('development only')
    rows=defaultdict(dict)
    if record['key'].endswith('-Instruct'):
        for r in record['generation']:rows[r['family']][r['index']]=float(r['success'])
    else:
        for r in record['items']:rows[r['source']][r['id']]=-r['stats'][1]/r['stats'][0]
    if len(rows)!=3 or any(len(x)!=32 for x in rows.values()):raise ValueError('development panel')
    cells=tuple((s,k) for s in sorted(rows) for k in sorted(rows[s]))
    values=np.asarray([rows[s][k] for s,k in cells],dtype='d').reshape(3,32)
    expected=record['primary'] if record['key'].endswith('-Instruct') else -record['primary']
    if not np.isclose(values.mean(),expected,atol=1.e-10):raise ValueError('wrong primary')
    return cells,values

def effect(terms,draws=20000,seed=20261229):
    data=None
    for coefficient,record in terms:
        cells,values=responses(record)
        if data is None:
            data=np.zeros_like(values)
            index=cells
        if index!=cells:raise ValueError('unpaired panels')
        data+=coefficient*values
    rng=np.random.default_rng(seed)
    boots=np.zeros(draws)
    for row in data:boots+=rng.choice(row,size=(draws,len(row))).mean(1)/len(data)
    return dict(gain=float(data.mean()),se=float(boots.std(ddof=1)),
                ci95=np.quantile(boots,[.025,.975]).tolist(),draws=draws)

def choose(candidates,latency,storage):
    """Input is method -> {seed: development result}. Call after fitting every required seed."""
    seeds=sorted(next(iter(candidates.values())))
    if not seeds or not candidates or any(sorted(m)!=seeds for m in candidates.values()):
        raise ValueError('unmatched draws')
    keys={r['key'] for entries in candidates.values() for r in entries.values()}
    if len(keys)!=1:raise ValueError('mixed leaderboards')
    chat=keys.pop().endswith('-Instruct')
    def avg(code,field):
        return float(np.mean([d['total'][field] for d in candidates[code].values()]))
    primary={m:float(np.mean([responses(r)[1].mean() for r in scores.values()])) for m,scores in candidates.items()}
    top=min(candidates,key=lambda k:(-primary[k],k))
    contrasts={}
    for m in candidates:
        terms=[(s/len(seeds),candidates[k][t]) for k,s in [(top,1),(m,-1)] for t in seeds]
        contrasts[m]=effect(terms)
    tied=[m for m,x in contrasts.items() if x['gain']<=x['se']+1.e-14]
    def order(m):
        return (avg(m,'nll') if chat else 0.,-avg(m,'accuracy_pct'),-avg(m,'agreement_pct'),
                latency[m],storage[m],m)
    return dict(selected=min(tied,key=order),primary_leader=top,nll_leader=min(candidates,key=lambda m:(avg(m,'nll'),m)),
                within_se=sorted(tied),contrasts=contrasts,seeds=seeds)

def frontier(candidates,latencies):
    values={m:float(np.mean([responses(r)[1].mean() for r in by_seed.values()])) for m,by_seed in candidates.items()}
    return sorted(m for m in values if not any(
        values[q]>=values[m] and latencies[q]<=latencies[m] and (values[q]>values[m] or latencies[q]<latencies[m])
        for q in values))
