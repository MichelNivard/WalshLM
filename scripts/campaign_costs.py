"""Reconcile completed campaign receipts, earlier interrupted work and wall time. No prompts needed."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,statistics,time
from scripts.quality_tables import DATA,table,require,ident,read
from scripts.audit_lock import LOCK,sha256
from scripts.campaign_status import ROOT,last

STAGES=('quality','core','chat','deployed','judge','rewrite_review')

def interval(start,end):
    require(0<start<=end,'attempt timestamps')
    return end-start

def earlier(stage,plan):
    rows=defaultdict(list)
    for path in sorted((DATA/'campaign').glob(stage+'-resume-*.json')):
        d=read(path)
        require(stage==d['stage'] and d['plan']==plan and d['pause']<d['resumed'],'resume identity')
        for uid,r in d['jobs'].items():
            require(uid==ident(r['job']) and sha256(r['pre_pause_hash']),'resume job')
            require(0<r['batches']<=r['items']==sum(r['by_task'].values()),'saved work')
            start=r['first_lock_created']
            seconds=interval(start,d['pause'])
            require(round(seconds,3)==r['seconds_until_pause'],'prior time')
            rows[uid].append((start,d['pause'],r['prior_gpu'],d['resumed']))
    return rows

def details(row,attempts):
    job=row['job']
    uid=ident(job)
    require(row['gpu'] in (0,1),'card')
    prior=0.
    available=0.
    for start,end,card,resume in attempts:
        require(card in (0,1) and available<=start and end<resume,'overlapping attempts')
        prior+=interval(start,end)
        available=resume
    require(available<=row['started'],'worker started before restart')
    final=interval(row['started'],row['ended'])
    return dict(job_id=uid,stage=job['stage'],checkpoint=job['key'],method=job['label'],split=job['split'],
        alias_of=row['alias'],gpu=row['gpu'],attempts=len(attempts)+1,prior_s=round(prior,3),
        final_s=round(final,3),total_s=round(prior+final,3))

def accounts(stage,report):
    spec=report['spec']
    require(spec['stage']==stage and spec['freeze']==ident(read(LOCK)),'different campaign')
    plan=ident(spec)
    prior=earlier(stage,plan)
    order=sorted(report['jobs'].items(),key=lambda x:x[1]['started'])
    seen=set()
    spans=defaultdict(list)
    rows=[]
    for uid,r in order:
        require(uid==ident(r['job']) and r['job']['stage']==stage,'job id')
        require(bool(r['digests']),'missing receipts')
        for name,h in r['digests'].items():
            p=Path(name)
            require(p.parts[0]=='results' and '..' not in p.parts and name not in seen,'unexpected receipt')
            with p.open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==h,'changed output '+name)
            seen.add(name)
        previous=prior.pop(uid,[])
        for start,end,gpu,resume in previous:spans[gpu].append((start,end))
        spans[r['gpu']].append((r['started'],r['ended']))
        rows.append(details(r,previous))
    require(rows and not prior,'missing attempts')
    for runs in spans.values():
        runs.sort()
        require(all(a[1]<=b[0] for a,b in zip(runs,runs[1:])),'one card double counted')
    return rows

def forecast(stage):
    """Approximate work remaining under equal throughput on two boards. No speed claim."""
    require(stage in ('quality','core','chat'),'estimate available for repeated suites only')
    path,=(ROOT/'evaluation'/stage).glob('*/plan.json')
    d=read(path)
    require(path.parent.name==ident(d['spec']),'wrong queue')
    prior=earlier(stage,path.parent.name)
    observed=defaultdict(list)
    todo=[]
    for j,dependency in d['tasks']:
        uid=ident(j)
        if dependency and (stage!='quality' or dependency['label']!='bf16'):continue
        family=j['key']+('/'+j['split'] if j['split'] else '')
        dest=path.parent/(uid+'.json')
        if not dest.exists():
            todo.append((family,uid))
            continue
        row=read(dest)
        require(row['job']==j and row['spec']==path.parent.name and row['alias'] is None,'completed run')
        observed[family].append(details(row,prior[uid])['total_s'])
    now=time.time()
    active=[last(f,now) for f in (ROOT/'locked').glob(stage+'-0-*.log')]
    active={r['job'] for r in active if r['status']=='running' and 'job' in r}
    remaining=0
    unknown=set()
    for family,uid in todo:
        if not observed[family]:
            unknown.add(family)
            continue
        used=0
        if uid[:10] in active:
            start=(path.parent/(uid+'.lock')).stat().st_mtime
            for begin,end,gpu,resume in prior[uid]:
                used+=interval(begin,end)
                start=resume
            used+=max(0,now-start)
        remaining+=max(0,statistics.median(observed[family])-used)
    for family,t in sorted(observed.items()):
        if t:print(family,len(t),'completed, median',round(statistics.median(t)),'seconds')
    print(len(todo),'distinct suites pending or active')
    if unknown:print('Waiting for first full measurements of',', '.join(sorted(unknown)))
    else:print(f'{remaining/7200:.1f} hours at two-worker capacity from medians, ignoring queue imbalance and downtime')

def run(stage,verify):
    report=read(DATA/'campaign'/(stage+'.json'))
    data=accounts(stage,report)
    table('campaign/'+stage+'-cost',data,verify)
    work=[r for r in data if r['alias_of'] is None]
    print(stage,len(work),'measured jobs,',len(data)-len(work),'aliases,',
          round(sum(r['total_s'] for r in work)/3600,3),'worker-hours including startup and cooling')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.live:forecast(args.stage)
    else:run(args.stage,args.verify)

