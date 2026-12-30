"""Report private queue progress and elapsed times without opening any generated response or score."""
from pathlib import Path
import json,sys,time,statistics,hashlib

ROOT=Path('.local')
def load(p):return json.loads(p.read_bytes())
def ident(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def one(plan,now):
    data=load(plan)
    spec=data['spec']
    if plan.parent.name!=ident(spec):raise ValueError('wrong plan id')
    jobs={ident(job):job for job,dependency in data['tasks']}
    if len(jobs)!=len(data['tasks']):raise ValueError('duplicate task')
    done=0
    elapsed={}
    aliases=0
    for uid,q in jobs.items():
        path=plan.parent/(uid+'.json')
        if not path.exists():continue
        row=load(path)
        if row['job']!=q or row['spec']!=plan.parent.name or row['started']>row['ended']:raise ValueError('receipt')
        done+=1
        if row['alias'] is not None:aliases+=1
        else:
            group=q['key']+('/'+q['split'] if q['split'] else '')
            elapsed.setdefault(group,[]).append(row['ended']-row['started'])
    wall={k:dict(n=len(v),median_s=round(statistics.median(v),1),total_s=round(sum(v),1)) for k,v in elapsed.items()}
    return dict(phase=spec['stage'],planned=len(jobs),receipts=done,aliases=aliases,measured=wall,
                plan=plan.parent.name,age_s=round(now-plan.stat().st_mtime))

def backwards(path,chunk=16384):
    """Scan past long runs of sensor samples. Stop at the latest worker or job boundary."""
    with path.open('rb') as f:
        end=f.seek(0,2)
        tail=b''
        while end:
            start=max(0,end-chunk)
            f.seek(start)
            parts=(f.read(end-start)+tail).split(b'\n')
            end=start
            tail=parts[0][:256]
            for line in reversed(parts[1:]):yield line[:256].decode('utf8','replace')
        if tail:yield tail.decode('utf8','replace')

def last(path,now):
    # Restrict output to our controller's identifiers. Never copy log text.
    status='running'
    state={}
    for line in backwards(path):
        fields=line.split()
        if not fields:continue
        if fields[0].isdigit() and len(fields)>2 and fields[1]=='exit':
            status='exited' if fields[2]=='0' else 'failed'
            break
        if fields[0]=='begin' and len(fields)>2 and len(fields[1])==64 and all(
                c in '0123456789abcdef' for c in fields[1]):
            state['job']=fields[1][:10]
            break
        if fields[0].isdigit() and fields[1:2]==['begin']:break
    age=round(now-path.stat().st_mtime)
    if status=='running' and age>=900:status='inspect'
    return dict(worker=path.stem,status=status,age_s=age,**state)

def times(now):
    root=ROOT/'timing'
    path=root/'active.json'
    if not path.is_file():return {}
    f=load(path)
    if f.get('status')=='complete':return dict(scope=f['scope'],complete=True)
    return dict(scope=f['scope'],checkpoint=f['key'],case=f['index']+1,count=f['count'],
                elapsed_s=round(now-f['time']))

def run():
    now=time.time()
    panels=[one(f,now) for f in sorted((ROOT/'evaluation').glob('*/*/plan.json'))]
    workers=[last(f,now) for f in sorted((ROOT/'locked').glob('*.log'))]
    status=dict(stop=(ROOT/'STOP').exists(),panels=panels,workers=workers,timing=times(now))
    if '--json' in sys.argv:print(json.dumps(status,indent=2))
    else:
        if status['stop']:print('Stop requested')
        for d in panels:
            print(d['phase'],d['plan'][:10],d['receipts'],'of',d['planned'],'receipts including',d['aliases'],'aliases')
            for label,row in d['measured'].items():print(' ',label,'median seconds',row['median_s'],'n',row['n'])
        for d in workers:
            if d['status']!='exited':print(d['worker'],d['status'],d.get('job',''),d['age_s'],'s since log write')
        if status['timing']:print('Timing',status['timing'])

if __name__=='__main__':run()

