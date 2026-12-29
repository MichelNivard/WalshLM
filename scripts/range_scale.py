"""Follow-up to the large reciprocal tests. Selection is restricted to the two 1x range arms."""
import sys,os,fcntl,gc
from pathlib import Path
from scripts.candidates import gather,counterpart,rank
from scripts.follow import BIG,wait_for
from evaluation.freeze import RATES,FROZEN
from walshlm.queue import ident,atomic,read,sha

def choose(key,r,entries):
    band={s:e for s,e in entries.items() if e['rate']==r and e['eligible'] and
        any(x in e['stages'] for x in ('page','wide')) and 1729 in e['runs']}
    if len(band)!=2 or {e['method']['mode'].split('-')[-1] for e in band.values()}!={'wide','page'}:
        raise ValueError('incomplete range comparison')
    chat=key.endswith('Instruct')
    if len({ident(counterpart(e['method'])) for e in band.values()})!=1:raise ValueError('treatments')
    board=rank(band,chat,[1729])
    def order(s):
        vals=band[s]['scores'][1729]['total']
        return (vals['nll'] if chat else 0.,-vals['accuracy_pct'],-vals['agreement_pct'])
    target=min(order(s) for s in board['within_se'])
    advance=[s for s in sorted(board['within_se']) if order(s)==target]
    return dict(advance=advance,board=board,runs={s:e['runs'][1729] for s,e in band.items()})

def plan(key,entries):
    if key not in BIG or FROZEN.exists():raise ValueError('scope')
    rows={r:choose(key,r,entries) for r in RATES}
    methods=[]
    for r in RATES:
        for s in rows[r]['advance']:
            sig=entries[s]['method']
            if sig['A']!=1 or sig['B']!=1 or sig['weighting']!='uniform' or sig['prose']:
                raise ValueError('calibration control')
            methods.append(dict(sig,A=4,B=4))
            if key.endswith('Instruct'):
                methods.extend([dict(sig,weighting='hybrid'),dict(sig,prose=True)])
    return dict(key=key,rates=rows,treatments=methods,seeds=[1729],selection_split='development')

def selected(key):
    d=plan(key,gather(key))
    path=Path('results')/('range-plan-'+key+'.json')
    if path.exists() and read(path)!=d:raise ValueError('changed selection')
    if not path.exists():atomic(path,d)
    return d

def probe(key,sig):
    import torch
    from scripts import wide_fit,recheck,replicate
    from walshlm.queue import launch
    recipe=dict(replicate.recipe(sig,1729),depth=1)
    cfg=(recheck.plan if sig['mode']=='nv' else wide_fit.plan)(key,recipe)
    run=launch(cfg)
    run.execute()
    run.verify(True)
    stats=read(run.path/'u-00000000.json')['metrics']
    if stats['input_tokens']!=32768:raise ValueError('bad input count')
    print('probe',run.path.name,stats['peak'],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return dict(run=run.path.name,peak=stats['peak'],input_tokens=stats['input_tokens'])

def confirm(key):
    d=selected(key)
    entries=gather(key)
    info={}
    for sig in d['treatments']:
        for tag in [sig,counterpart(sig)]:
            s=ident(tag)
            if s not in entries or 1729 not in entries[s]['runs']:raise ValueError('missing fit '+s)
            info[s]=entries[s]['runs'][1729]
    dest=Path('results')/('range-followup-'+key+'.json')
    if read(dest)['runs']!=info or read(dest)['decision']!=ident(d):raise ValueError('follow-up result')

def execute(key):
    import torch
    from scripts import replicate
    if torch.cuda.device_count()!=1:raise ValueError('one GPU')
    d=selected(key)
    probes={}
    runs={}
    for sig in d['treatments']:
        for tag in [counterpart(sig),sig]:
            s=ident(tag)
            if s in runs:continue
            if tag['A']==4:probes[s]=probe(key,tag)
            need=max(10*2**30,int(probes.get(s,{}).get('peak',0)*1.5))
            if need>18*2**30:raise ValueError('check memory use before continuing')
            wait_for('GPU headroom',lambda:torch.cuda.mem_get_info()[0]>=need)
            runs[s]=replicate.ensure(key,tag,1729,'range-scale')
    atomic(Path('results')/('range-followup-'+key+'.json'),dict(key=key,decision=ident(d),probes=probes,runs=runs))
    confirm(key)

def main(action,*keys):
    with Path('.local/range-followup.lock').open('a') as lock:
        # A follow-up can have been started before Base draw verification. Wait for its receipt.
        fcntl.flock(lock,fcntl.LOCK_EX)
        for key in keys:
            if key not in BIG:raise ValueError(key)
            if action=='fit':execute(key)
            elif action=='plan':print(selected(key)['treatments'])
            elif action=='verify':confirm(key)
            else:raise ValueError(action)
if __name__=='__main__':main(*sys.argv[1:])
