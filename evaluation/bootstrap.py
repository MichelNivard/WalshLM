"""Paired percentile intervals. One sampling unit is an entire item, including all of its turns."""
from collections import defaultdict
import hashlib
import numpy as np

DRAWS=20000
SEED=20261229

def resample(array,groups,slug,draws=DRAWS):
    """Return original totals and paired replicate totals, summing over independently sampled strata."""
    x=np.asarray(array,dtype='d')
    if x.ndim!=3 or not x.size or len(groups)!=len(x) or not np.isfinite(x).all():raise ValueError('invalid rows')
    strata=defaultdict(list)
    for i,group in enumerate(groups):strata[group].append(i)
    rng=np.random.default_rng([SEED,*np.frombuffer(hashlib.sha256(slug.encode()).digest()[:16],dtype='<u4')])
    totals=np.zeros((draws+1,*x.shape[1:]),'d')
    totals[0]=x.sum(axis=0,dtype='d')
    for key in sorted(strata):
        values=x[strata[key]].reshape(len(strata[key]),-1)
        n=len(values)
        # Exact multinomial aggregation of identical joint outcomes across all methods.
        distinct,counts=np.unique(values,axis=0,return_counts=True)
        chunk=min(1024,max(1,2**18//len(distinct)))
        for i in range(1,len(totals),chunk):
            block=totals[i:i+chunk]
            if len(distinct)*3<n:
                weights=rng.multinomial(n,counts/n,size=len(block))
                sums=weights@distinct
            else:
                ids=rng.integers(0,n,(len(block),n))
                offsets=np.arange(len(block),dtype='i8')[:,None]*n
                weights=np.bincount((ids+offsets).ravel(),minlength=len(block)*n).reshape(-1,n)
                sums=weights@values
            block+=sums.reshape(block.shape)
    return totals

def interval(a):
    x=np.asarray(a,'d')
    if x.ndim!=1 or len(x)<2:raise ValueError('need replicates')
    ok=np.isfinite(x[1:])
    if not np.isfinite(x[0]):return dict(estimate=None,ci95=None,valid_draws=int(ok.sum()))
    return dict(estimate=float(x[0]),ci95=np.quantile(x[1:][ok],[.025,.975]).tolist() if ok.any() else None,
                valid_draws=int(ok.sum()))

def contrasts(values,labels,controls,token=False):
    if len(set(labels))!=len(labels):raise ValueError('duplicate label')
    out={}
    for i,name in enumerate(labels):
        ans=dict(absolute={k:interval(x[:,i]) for k,x in values.items()},comparisons={})
        for control in dict.fromkeys(controls):
            if control==name:continue
            j=labels.index(control)
            comp={}
            for key,x in values.items():
                if token and key=='perplexity':
                    comp['relative_perplexity_pct']=interval(100*(x[:,i]/x[:,j]-1))
                elif token and key=='nll':
                    comp['excess_nll']=interval(x[:,i]-x[:,j])
                else:comp[key+'_pp']=interval(100*(x[:,i]-x[:,j]))
            ans['comparisons'][control]=comp
        out[name]=ans
    return out

def align(panel,fields):
    names=list(panel)
    def key(r):return tuple(r[f] for f in fields)
    ids=[key(r) for r in panel[names[0]]]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('duplicate or empty panel')
    for name in names[1:]:
        if [key(r) for r in panel[name]]!=ids:raise ValueError('item alignment '+name)
    return names

def samples(panel,groups,slug,fn,draws=DRAWS):
    array=np.array([[fn(r) for r in rows] for rows in panel.values()],'d').transpose(1,0,2)
    return resample(array,groups,slug,draws)

def ratios(a):
    z=a[:,:,0::2]
    n=a[:,:,1::2]
    return np.divide(z,n,out=np.full_like(z,np.nan),where=n>0)

def token_panel(panel,controls,slug,field='primary',draws=DRAWS):
    labels=align(panel,['domain','origin','length'])
    first=panel[labels[0]]
    def get(row):return row['metrics'][field]
    for rows in panel.values():
        for x,y in zip(first,rows,strict=True):
            if get(x)[0]!=get(y)[0]:raise ValueError('target mask')
    a=samples(panel,[r['domain'] for r in first],slug,get,draws)
    n=a[:,:,0]
    with np.errstate(divide='ignore',invalid='ignore'):
        values=dict(nll=a[:,:,1]/n,perplexity=np.exp(a[:,:,1]/n),agreement=a[:,:,2]/n,accuracy=a[:,:,3]/n)
    return dict(targets=int(n[0,0]),items=len(first),results=contrasts(values,labels,controls,token=True))

def task_panel(task,panel,slug,draws=DRAWS):
    names=align(panel,['id','index'])
    group=['all']*len(panel[names[0]])
    if task=='ifeval':
        keys=[level+'_level_'+ver+'_acc' for ver in ('strict','loose') for level in ('prompt','inst')]
        def score(row):
            out=[]
            for key in keys:
                v=np.atleast_1d(row[key])
                out.extend([v.sum(),len(v)])
            return out
        a=ratios(samples(panel,group,slug,score,draws))
        return dict(score=a.mean(axis=-1),**dict(zip(keys,a.transpose(2,0,1))))
    a=samples(panel,group,slug,lambda r:[r['correct']],draws)
    return dict(score=a[:,:,0]/len(group))

def combine(tasks):
    by=defaultdict(list)
    for k,data in tasks.items():by[k.split(':')[0]].append(data['score'])
    macro={k:np.mean(v,axis=0) for k,v in by.items()}
    return dict(mean=np.mean(list(macro.values()),axis=0),**macro)

def responses(name,panel,slug,draws=DRAWS):
    labels=align(panel,['id','category','turn'])
    rows=panel[labels[0]]
    if name=='mt':
        # Joint first and second replies contribute one conversation to the resampling frame.
        ids=[r['id'] for r in rows if r['turn']==1]
        if len(rows)!=2*len(ids):raise ValueError('incomplete MT')
        merged={}
        for label,items in panel.items():
            lookup={(r['id'],r['turn']):r for r in items}
            merged[label]=[[lookup[q,t] for t in (1,2)] for q in ids]
        fields=['ended','empty','truncated']
        flat=samples(merged,[r[0]['category'] for r in merged[labels[0]]],slug,
            lambda pair:[r[k] for r in pair for k in fields],draws)/len(ids)
        return {'turn'+str(i+1)+'_'+key:flat[:,:,i*3+j] for i in range(2) for j,key in enumerate(fields)}
    groups=[(r['category'],r.get('history','')) for r in rows]
    fields=['ended','empty','truncated']
    def values(row):
        out=[]
        for k in fields:
            v=row[k]
            out.extend((0,0) if v is None else (v,1))
        if name=='rewrite':out.extend((2*row['overlap'],row['reference']+row['prediction']))
        return out
    if name=='behavior':fields+=['exact','exact_ended','role_leak','valid_json','duplicate_4gram_fraction']
    elif name!='rewrite':raise ValueError(name)
    a=ratios(samples(panel,groups,slug,values,draws))
    if name=='rewrite':fields.append('micro_rouge_l')
    return dict(zip(fields,a.transpose(2,0,1)))

def judge(items,slug,draws=DRAWS):
    by=defaultdict(dict)
    for row in items:
        if row['turn'] in by[row['id']]:raise ValueError('duplicate judgment')
        by[row['id']][row['turn']]=row
    def stats(r):
        score={'win':1.,'loss':0.,'tie':.5,'invalid':None}[r['outcome']]
        return [score or 0.,int(score is not None),int(r['reversal'] or 0),int(r['disagree'] or 0)]
    groups=[x[1]['category'] for x in by.values()]
    raw=[[stats(x[t]) for t in (1,2)] for x in by.values()]
    a=resample(raw,groups,slug,draws)
    out={}
    for k,z in [('all',a.sum(axis=1)),('turn1',a[:,0]),('turn2',a[:,1])]:
        with np.errstate(divide='ignore',invalid='ignore'):
            out[k]={name:interval(z[:,index]/z[:,1]) for name,index in
                [('win_equivalent',0),('reversal_given_valid',2),('disagreement_given_valid',3)]}
    return out
