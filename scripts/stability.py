"""Shortlist on development, repeat matched fits on common seeds and freeze auditable choices."""
from pathlib import Path
import numpy as np
import sys
from scripts.candidates import gather,counterpart,rank
from evaluation.freeze import KEYS,RATES,FROZEN
from walshlm.queue import atomic,read,sha,ident
from walshlm.ranking import effect

RANKS=(*RATES,'nv')

def counts(key):
    chat=key.endswith('Instruct')
    if '135M' in key:
        result=dict(cross=64,objective=16,r1=9,r2=16 if chat else 8,r3=12,context=8 if chat else 12,
            wide=3,page=3)
        result['objective-extra']=20
        if chat:result.update(chat=16,recheck=24,**{'chat-extra':8})
    else:result=dict(anchor=3+int(chat),pilot=9 if chat else 6,wide=3,page=3,short=3)
    return result

def require(key):
    if key not in KEYS:raise ValueError('unknown checkpoint')
    if FROZEN.exists():raise FileExistsError('the boards are already locked')
    for stage,n in counts(key).items():
        if len(list((Path('.local/grid')/key/stage).glob('*.json')))!=n:
            raise ValueError(f'{key} missing {stage} trials')
    if '135M' in key:
        from scripts.trajectory import analyze
        t=analyze(key)
        if not t['cross_complete'] or t['pending']:raise ValueError('calibration panel incomplete')
    else:
        from scripts.range_scale import confirm
        confirm(key)
    if key.endswith('Instruct'):
        other=key.removesuffix('-Instruct')
        base=read(Path('results/choices')/(other+'.json'))
        if base['checkpoint']!=other:raise ValueError('transfer checkpoint')
        e=gather(key)
        for rate in RATES:
            sig=base['methods'][rate]['signature']
            if 1729 not in e[ident(sig)]['runs']:raise ValueError('transfer missing')

def seeds(key):
    return [1729,3253,5051] if '135M' in key else [1729,3253]

def transfer(other):
    if other not in KEYS or other.endswith('Instruct'):raise ValueError(other)
    base=read(Path('results/choices')/(other+'.json'))
    key=other+'-Instruct'
    items=[base['methods'][r]['signature'] for r in RATES]
    if any(s['prose'] or s['weighting']!='uniform' for s in items):raise ValueError('Base configuration')
    atomic(Path('.local/panels')/(key+'-transfer.json'),dict(key=key,treatments=items,seeds=[1729],
        base=ident(base)))

def shortlist(key,entries):
    """Include all candidates tied before latency. It may affect which ones win."""
    chat=key.endswith('Instruct')
    out=dict(key=key,scores={},seeds=seeds(key),treatments=[])
    keep=set()
    for r in RANKS:
        band={s:e for s,e in entries.items() if e['eligible'] and 1729 in e['runs'] and e['rate']==r}
        if not band:raise ValueError('no results for '+r)
        board=rank(band,chat,[1729])
        for s,e in band.items():
            ctr=entries.get(ident(counterpart(e['method'])))
            if not ctr or not ctr['eligible'] or 1729 not in ctr['runs']:raise ValueError('missing matched fit')
        def early(s):
            t=band[s]['scores'][1729]['total']
            return (t['nll'] if chat else 0.,-t['accuracy_pct'],-t['agreement_pct'])
        best=min(map(early,board['within_se']))
        selected={s for s in board['within_se'] if early(s)==best}
        selected.add(board['primary_leader'])
        if chat:
            selected.add(board['nll_leader'])
            # Always carry a chat-calibrated finalist, even when a prose ablation leads.
            native={s:e for s,e in band.items() if not e['method']['prose']}
            best_chat=rank(native,chat,[1729]) if len(native)<len(band) else board
            selected.update(best_chat[p] for p in ['primary_leader','nll_leader','selected'])
        keep.update(selected)
        out['scores'][r]=dict(first_draw=board,advance=sorted(selected))
    keep.update(ident(counterpart(entries[s]['method'])) for s in list(keep))
    out['treatments']=[entries[s]['method'] for s in sorted(keep)]
    out['release_runs']={s:entries[s]['runs'][1729] for s in sorted(keep)}
    return out

def stats(e,ctrl,seeds):
    trials={}
    for seed in seeds:
        d=e['scores'][seed]
        r=ctrl['scores'][seed]
        trials[str(seed)]=dict(run=d['method'],artifact=d['artifact'],primary=d['primary'],total=d['total'],
            generated=d['generated_scores'],matched_run=r['method'],matched_primary=r['primary'],
            matched_total=r['total'],matched_generated=r['generated_scores'])
    metrics={'primary':[x['primary'] for x in trials.values()]}
    for k in ('nll','perplexity','accuracy_pct','agreement_pct'):
        metrics[k]=[x['total'][k] for x in trials.values()]
    metrics['matched_difference']=[x['primary']-x['matched_primary'] for x in trials.values()]
    moments={k:dict(mean=float(np.mean(t)),sd=float(np.std(t,ddof=1)),low=min(t),high=max(t))
             for k,t in metrics.items()}
    contrast=effect([(sign/len(seeds),m['scores'][s]) for s in seeds for sign,m in [(1,e),(-1,ctrl)]])
    return dict(trials=trials,summary=moments,paired_primary_gain=contrast)

def decision(key,entries,panel,measurements):
    if panel['key']!=key or panel['seeds']!=seeds(key):raise ValueError('wrong replicate panel')
    chat=key.endswith('Instruct')
    common=panel['seeds']
    pool={ident(sig):entries[ident(sig)] for sig in panel['treatments']}
    speed={}
    for s,e in pool.items():
        trial=measurements[s]
        if (trial['artifact']!=e['scores'][1729]['artifact'] or trial['run']!=e['runs'][1729] or
            not (0<trial['median_ms']<float('inf')) or trial['repeats']!=7):raise ValueError('invalid timing')
        speed[s]=trial['median_ms']
    results={}
    for r in RANKS:
        subset={s:e for s,e in pool.items() if e['rate']==r}
        results[r]=rank(subset,chat,common,speed)
        if chat:
            native={s:e for s,e in subset.items() if not e['method']['prose']}
            results[r]['dialogue']=rank(native,chat,common,speed)
    methods={}
    lookup={}
    def add(label,s,control=None):
        e=pool[s]
        sig=e['method']
        methods[label]=dict(signature=sig,signature_id=s,runs={str(k):e['runs'][k] for k in common},
            projection_bytes=e['bytes'],match=control)
        lookup.setdefault(s,label)
    # Use one shared label for matching hyperparameters. Keep a distinct strongest reference.
    for rate in RATES:
        best=results[rate]['dialogue' if chat else 'selected']
        s=best['selected'] if chat else best
        ctrl=ident(counterpart(pool[s]['method']))
        if ctrl not in lookup:add('matched' if rate=='4.5' else 'matched-'+rate,ctrl)
        add(rate,s,lookup[ctrl])
    add('strongest',results['nv']['selected'])
    if chat:
        for r in RATES:
            s=results[r]['nll_leader']
            if s in lookup:continue
            ctrl=ident(counterpart(pool[s]['method']))
            if ctrl not in lookup:add('matched-nll-'+r,ctrl)
            add('nll-'+r,s,lookup[ctrl])
    stable={s:dict(signature=e['method'],rate=e['rate'],latency=measurements[s],
        **stats(e,pool[ident(counterpart(e['method']))],common)) for s,e in pool.items()}
    return dict(checkpoint=key,split='development',release_seed=1729,seeds=common,
        methods=methods,selection=results,replicates=stable,first_draw=panel['scores'],
        policy=sha('PROTOCOL.md'),panel=ident(panel))

def main(action,key):
    if action=='transfer':return transfer(key)
    if action not in ('preview','plan','decide'):raise ValueError(action)
    if action!='preview':require(key)
    entries=gather(key)
    panel=shortlist(key,entries)
    print(key,'independent methods and controls',len(panel['treatments']),flush=True)
    for r,x in panel['scores'].items():
        print(r,[(s[:10],entries[s]['method']['mode'],entries[s]['method']['variant'],
            entries[s]['method']['A'],entries[s]['method']['B']) for s in x['advance']],flush=True)
    if action=='preview':return
    file=Path('.local/panels')/(key+'.json')
    if file.exists() and read(file)!=panel:raise ValueError('panel has changed')
    if action=='plan':
        atomic(file,panel)
        return
    if not file.exists():raise ValueError('replicate the planned treatments first')
    from runtime.measure import development_latency
    measured=development_latency(panel)
    d=decision(key,entries,panel,measured)
    out=Path('results/choices')/(key+'.json')
    if out.exists() and d!=read(out):raise ValueError('preserve previous decision')
    atomic(out,d)

if __name__=='__main__':main(*sys.argv[1:])
