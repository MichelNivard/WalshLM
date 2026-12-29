"""Report the exact follow-up contrasts that were selected from the first range pair."""
from pathlib import Path
import sys
from scripts.candidates import gather,counterpart
from scripts.range_report import contrasts
from scripts.follow import BIG
from walshlm.queue import atomic,read,ident
from walshlm.ranking import effect

def short(d):
    return {f:d[f] for f in ('method','artifact','total','primary','generated_scores')}

def collect(key,partial=False):
    if key not in BIG:raise ValueError(key)
    path=Path('results')/('range-plan-'+key+'.json')
    plan=read(path)
    if plan['selection_split']!='development' or plan['seeds']!=[1729]:raise ValueError('scope')
    entries=gather(key)
    init=Path('results/dev/initial')/key
    base={k:read(init/(mode+'.json')) for k,mode in [('bf16','bf16'),('original','nv')]}
    def lookup(signature):
        e=entries.get(ident(signature))
        if not e or 1729 not in e['runs']:return None
        if not e['eligible'] or e['method']!=signature:raise ValueError('signature')
        return e['scores'][1729]
    results=[]
    for arm in plan['treatments']:
        baseline=dict(arm,A=1,B=1,weighting='uniform',prose=False)
        if baseline==arm:raise ValueError('unchanged arm')
        ref=lookup(baseline)
        ctrl=lookup(counterpart(baseline))
        proposed=lookup(arm)
        matched=lookup(counterpart(arm))
        if ref is None or ctrl is None:raise ValueError('incomplete pilot')
        if proposed is None or matched is None:
            if partial:continue
            raise ValueError('missing fit')
        if baseline['mode']!=arm['mode']:raise ValueError('different representation')
        row=dict(fit=short(proposed),signature=arm,reference=short(ref),matched=short(matched),
            reference_matched=short(ctrl),contrasts={k:contrasts(proposed,t) for k,t in
                dict(baseline=ref,matched=matched,**base).items()},
            control_change=contrasts(matched,ctrl),
            paired_interaction=effect([(1,proposed),(-1,ref),(-1,matched),(1,ctrl)]))
        results.append(row)
        print(arm['mode'],arm['A'],arm['weighting'],arm['prose'],row['contrasts']['baseline']['quality'],flush=True)
    data=dict(development=True,plan=ident(plan),key=key,seed=1729,rows=results,
        labels='Fit minus reference. Positive primary effect favors fit. Interaction subtracts the matching NVFP4 effect.',
        controls={k:short(t) for k,t in base.items()})
    if not partial:
        record=read(Path('results')/('range-followup-'+key+'.json'))
        if record['decision']!=ident(plan):raise ValueError('wrong follow-up')
        for r in results:
            if r['fit']['method']!=record['runs'][ident(r['signature'])]:raise ValueError('wrong fit')
            if r['matched']['method']!=record['runs'][ident(counterpart(r['signature']))]:raise ValueError('wrong control')
        atomic(Path('results')/('range-changes-'+key+'.json'),data)
    else:atomic(Path('.local')/('range-changes-'+key+'.json'),data)
if __name__=='__main__':collect(sys.argv[1],'--partial' in sys.argv)
