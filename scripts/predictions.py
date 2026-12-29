"""Separate accuracy changes from disagreements that leave both models wrong."""
from scripts.quality_tables import KEYS,DATA,table,read,require,close
from scripts.token_audit import inspect,LOCK
import sys

def changes(metrics):
    t=metrics['primary']
    a=metrics['teacher_right']
    z=metrics['teacher_wrong']
    require(a['n']+z['n']==t['n'],'teacher partition')
    require(a['correct']==a['matches'] and a['matches']+z['matches']==t['matches'],'match partition')
    lost=a['n']-a['correct']
    gained=z['correct']
    changed_wrong=z['n']-z['matches']-gained
    changed=t['n']-t['matches']
    require(changed==lost+gained+changed_wrong,'disagreements')
    require(t['correct']==a['n']+gained-lost,'net change')
    require(all(int(n)==n and n>=0 for n in (lost,gained,changed_wrong,a['correct'],z['matches'])),'counts')
    return dict(correct_both=a['correct'],wrong_same=z['matches'],lost=lost,gained=gained,
                wrong_different=changed_wrong,disagreements=changed,accuracy_delta_pp=100*(gained-lost)/t['n'])

def strip(base,original):
    return {prefix+k:m[k] for prefix,m in [('',base),('original_',original)]
            for k in ('perplexity','agreement_pct','accuracy_pct')}

def collect(key,lock,partial=False):
    stats,_=inspect(key,'main',lock,partial)
    root=DATA/'quality'/key/'decoded'/'main'
    def fetch(tag):return read(root/(tag+'.json'))['summary']
    teacher=fetch('bf16')['metrics']
    original=fetch('original')['metrics']
    rows=[]
    parts=[]
    for tag in stats:
        summary=fetch(tag)
        m=summary['metrics']
        require(set(m)==set(teacher),'strata')
        x=m['primary']
        v=changes(m)
        close(v['accuracy_delta_pp'],x['accuracy_pct']-teacher['primary']['accuracy_pct'])
        margins=[m[k] for k in m if k.startswith('margin_') and float(k.split('_')[1])>.5]
        high=sum(a['n'] for a in margins)
        flips=sum(a['n']-a['matches'] for a in margins)
        require(flips==summary['high_margin_flips'],'margin threshold')
        name=dict(checkpoint=key,method=tag)
        rows.append(dict(**name,targets=x['n'],**v,high_margin_targets=high,high_margin_flips=flips,
                         kl=summary['kl'],kl_count=summary['kl_count'],**strip(x,original['primary'])))
        for k,r in sorted(m.items()):
            if not k.startswith(('teacher_','positions_','margin_','entropy_','source/')):continue
            ref=teacher[k]
            require(r['n']==ref['n'] and ref['matches']==r['n'],'aligned targets')
            parts.append(dict(**name,subset=k,targets=r['n'],matches=r['matches'],correct=r['correct'],
                            excess_nll_over_bf16=r['nll']-ref['nll'],**strip(r,original[k])))
    return rows,parts

def run(verify):
    lock=read(LOCK)
    rows=[]
    parts=[]
    for key in KEYS:
        a,b=collect(key,lock)
        rows.extend(a)
        parts.extend(b)
    table('prediction-changes',rows,verify)
    table('prediction-subsets',parts,verify)

if __name__=='__main__':run('--verify' in sys.argv)

