"""Repeat the 3-bit Instruct selector-count contrast independent of finalist status."""
import sys,os,fcntl
from pathlib import Path
from scripts.follow import ROOT,SMALL,finished,wait_for,run
KEY=SMALL[1]
PANEL=Path('.local/panels/selector-count.json')

def build():
    from scripts.candidates import gather,counterpart,signature
    from walshlm.queue import ident,atomic,read
    entries=gather(KEY)
    arms=[signature(dict(mode='pair',keep=n,mix=1.)) for n in (128,32)]
    arms.append(counterpart(arms[0]))
    baseline=[entries[ident(x)]['runs'][1729] for x in arms]
    if [read(ROOT/KEY/p)['id'] for p in ['cross/cross-06.json','r1/r1-001.json','cross/cross-04.json']]!=baseline:
        raise ValueError('baseline mismatch')
    panel=dict(key=KEY,seeds=[1729,3253,5051],treatments=arms)
    if PANEL.exists() and read(PANEL)!=panel:raise ValueError('panel changed')
    atomic(PANEL,panel)
    print('panel',ident(panel),baseline,flush=True)

def report():
    from scripts.candidates import gather
    from walshlm.queue import ident,atomic,read
    from walshlm.ranking import effect
    from scripts.range_report import contrasts
    e=gather(KEY)
    panel=read(PANEL)
    arms=panel['treatments']
    controls={m:read(Path('results/dev/initial')/KEY/(m+'.json')) for m in ['bf16','nv']}
    terms=[]
    rows=[]
    def summary(r):return {k:r[k] for k in ('method','total','primary','generated_scores')}
    for seed in panel['seeds']:
        large,small,nv=[e[ident(x)]['scores'][seed] for x in arms]
        terms.extend([(1/3,small),(-1/3,large)])
        rows.append(dict(seed=seed,short=summary(small),full=summary(large),matched=summary(nv),
            differences={k:contrasts(small,v) for k,v in dict(full=large,matched=nv,**controls).items()}))
    result=dict(key=KEY,split='development',panel=panel,short_minus_full=effect(terms),
                references={k:summary(v) for k,v in controls.items()},rows=rows)
    atomic(Path('results/selector-count-draws.json'),result)
    print('complete selector count',result['short_minus_full'],flush=True)

def main():
    if Path('configs/locked.json').exists():raise ValueError('development only')
    with Path('.local/short-draws.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_for('additional small objective treatments',lambda:all(finished(k,'objective-extra',20) for k in SMALL))
        wait_for('small Base draw contrasts',lambda:finished(SMALL[0],'drawcheck',24))
        if not PANEL.exists():raise ValueError('run plan first')
        run('card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1),8,'replicate','panel',str(PANEL))
        report()

if __name__=='__main__':
    {'plan':build,'execute':main,'verify':report}[sys.argv[1]]()
