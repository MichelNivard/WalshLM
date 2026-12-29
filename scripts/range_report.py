"""Report additive coding effects and held-out comparisons relative to each matched pilot."""
import sys
from pathlib import Path
import numpy as np
from walshlm.queue import atomic,read,sha
from walshlm.metrics import paired
from walshlm.ranking import effect

def contrasts(d,ref):
    def stats(r):
        return {x['id']:(x['source'],x['stats']) for x in r['items']}
    a,b=stats(d),stats(ref)
    if a.keys()!=b.keys() or any(a[k][0]!=b[k][0] for k in a):raise ValueError('common panel')
    keys=sorted(k for k in a if a[k][1][0]>0 or b[k][1][0]>0)
    return dict(primary=effect([(1,d),(-1,ref)]),quality=paired([a[k][1] for k in keys],
                [b[k][1] for k in keys],[a[k][0] for k in keys]))

def collect(key):
    small='135M' in key
    root=Path('.local/grid')/key
    initial=Path('results/dev/initial')/key
    src=read(Path('results')/('source-'+key+'.json'))
    def fitted(path):
        r=read(path)
        dest=Path('results/dev/fitted')/key/(r['id']+'.json')
        if sha(dest)!=r['result_sha']:raise ValueError('scores')
        return read(dest)
    def summary(d):
        return {k:d[k] for k in ('total','primary','generated_scores','method','artifact')}
    rows=[]
    for j,mode in enumerate(('w4','pair','w2')):
        ctrl=root/'cross'/('cross-%02d.json'%[0,4,4][j]) if small else root/'anchor'/f'anchor-{int(j==0):03}.json'
        legacy=root/'cross'/('cross-%02d.json'%[3,6,5][j]) if small else root/'pilot'/f'pilot-{j:03}.json'
        if not (legacy.exists() and ctrl.exists()):continue
        controls=dict(bf16=read(initial/'bf16.json'),original=read(initial/'nv.json'),matched=fitted(ctrl),legacy=fitted(legacy))
        for kind in ('wide','page'):
            path=root/kind/f'{kind}-{j:03}.json'
            if not path.exists():continue
            r=fitted(path)
            rid=r['method']
            active=Path('.local/runs')/rid
            cfg=read(active/'spec.json')['config']
            if (cfg['mode']!=mode+'-'+kind or cfg['A']!=1 or cfg['B']!=1 or cfg['mix']!=float(j>0)
                or cfg['seed']!=1729 or cfg['key']!=key):raise ValueError('recipe mismatch')
            end=read(active/'complete.json')['result']
            if end['projection_bytes']!=src['budget_bytes'][j] or end['file_sha']!=r['artifact']:raise ValueError('bytes')
            stats=[read(p)['metrics'] for p in sorted(active.glob('u-*.json'))]
            if len(stats)!=src['layers']:raise ValueError('layer coverage')
            spread=[(m['details'][k],i,k[:-6]) for i,m in enumerate(stats) for k in m['details'] if k.endswith('.range')]
            groups=sum(z['groups'] for z,i,k in spread)
            if len(spread)!=src['projections'] or groups!=src['groups']:raise ValueError('group coverage')
            totals=dict(extended=sum(z['extended_groups'] for z,i,k in spread),groups=groups,
                per_projection=[dict(layer=i,projection=k,groups=z['groups'],extended=z['extended_groups']) for z,i,k in spread])
            if kind=='page':
                hist=np.sum([z['page_histogram'] for z,i,k in spread],0)
                if int(hist.sum())*32!=groups or hist@np.arange(33)!=totals['extended']:raise ValueError('pages')
                totals['histogram']=hist.tolist()
                totals['exponent_bits']=4*totals['extended']
                totals['header_bits']=int(hist.sum()+32*hist[1:].sum())
                totals['selector_bits']=16*groups-totals['exponent_bits']-totals['header_bits']
            model=read(Path('.local/fitted')/key/rid/'walshlm.json')
            result=dict(method=mode+'-'+kind,summary=summary(r),ranges=totals,projection_bytes=end['projection_bytes'],
                packed_bytes=model['file_bytes'],seconds=sum(m['seconds'] for m in stats),
                peak=max(m['peak'] for m in stats),references={n:summary(v) for n,v in controls.items()},
                differences={n:contrasts(r,v) for n,v in controls.items()})
            rows.append(result)
            controls[kind]=r
            print(key,result['method'],totals['extended'],'of',groups,result['differences']['legacy']['primary'],flush=True)
    if rows:atomic(Path('results')/('range-quality-'+key+'.json'),dict(key=key,split='development',rows=rows))
if __name__=='__main__':
    for key in sys.argv[1:]:collect(key)
