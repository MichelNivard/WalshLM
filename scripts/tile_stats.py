"""Audit event traces and test dispatch sensitivity to leaving each timing round out."""
from collections import Counter
import json,sys,math,hashlib
from pathlib import Path
from statistics import median

def choose(series,base,indices,wins):
    def score(key):return median(series[key][i] for i in indices)
    ok=[key for key,vals in series.items() if key==base or
        (score(key)<=.95*score(base) and sum(vals[i]<series[base][i] for i in indices)>=wins)]
    return min(ok,key=lambda key:(score(key),key))

def audit(variants,row,reference):
    series={k:list(map(median,v['event_ms'])) for k,v in variants.items()}
    for k,vals in series.items():
        n=row['stats'][k]
        if (len(vals)!=11 or min(vals)<=0 or not math.isclose(n['median_ms'],median(vals),rel_tol=1.e-10) or
            n['wins']!=sum(x<y for x,y in zip(vals,series[reference],strict=True))):raise ValueError('input timing')
    keep=choose(series,reference,range(11),8)
    if row['selected']!=keep or reference!=row['pilot']:raise ValueError('dispatch')
    # Preserve the win fraction by rounding 10 * 8 / 11 upward to 8. Timing rounds are not iid.
    picked=[]
    test=[]
    original=[]
    for i in range(11):
        k=choose(series,reference,[j for j in range(11) if j!=i],8)
        picked.append(k)
        test.append(series[k][i])
        original.append(series[reference][i])
    return dict(pick=keep,changed=keep!=reference,
            pilot=median(original),selected=median(series[keep]),
            ratio=median(original)/median(series[keep]),omit_each_ratio=median(original)/median(test),
            retained=sum(k==keep for k in picked),selected_error=variants[keep]['error'])

def key(row):return tuple(row[k] for k in ('mode','output','input','batch'))

def table(arch,profile):
    name={'hip':'hip-tile-profile','triton':'triton-tiles-profile'}[arch]
    data=Path('results',name+'.json').read_bytes()
    if hashlib.sha256(data).hexdigest()!=profile['sha256']:raise ValueError('profile hash')
    source=json.loads(data)['profiles']
    raw={key(x):x['variants'] for s in source for x in s['rows']}
    if len(raw)!=210 or len(profile['rows'])!=210 or set(raw)!=set(map(key,profile['rows'])):raise ValueError('panel')
    records=[]
    for row in profile['rows']:
        stats=audit(raw[key(row)],row,{'hip':'0','triton':'v2'}[arch])
        records.append(dict(dim=key(row),**stats))
    groups={}
    for b in (1,4,128):
        panel=[e for e in records if e['dim'][3]==b]
        if len(panel)!=70:raise ValueError('coverage')
        groups[str(b)]=dict(changed=sum(e['changed'] for e in panel),counts=dict(Counter(e['pick'] for e in panel)),
            unchanged_all_omissions=sum(e['retained']==11 for e in panel),n=len(panel),
            median_ratio=median(e['ratio'] for e in panel),median_omitted=median(e['omit_each_ratio'] for e in panel),
            max_error=max(e['selected_error'] for e in panel))
    return dict(groups=groups,measurements=records)

def report():
    path=Path('results/kernel-choices.json')
    source=json.loads(path.read_bytes())
    return dict(digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        runtimes={k:table(k,source[k]) for k in ('hip','triton')})

if __name__=='__main__':
    data=report()
    out=Path('results/kernel-sensitivity.json')
    txt=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    if out.exists() or '--verify' in sys.argv:
        if out.read_text()!=txt:raise ValueError('changed results')
    else:
        tmp=out.with_suffix('.partial')
        tmp.write_text(txt)
        tmp.replace(out)
    for k,r in data['runtimes'].items():
        for b,v in r['groups'].items():print(k,b,v)

