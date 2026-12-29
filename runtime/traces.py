"""Export just the counts, timings, fingerprints and device readings. Verify with the standard library."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,json,math,statistics
from itertools import chain

REPORT=Path('results/timing')
def encode(o):return json.dumps(o,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def digest(o):return hashlib.sha256(encode(o)).hexdigest()

def compact(r):
    # step_ms is formed from integer monotonic nanoseconds.
    ns=[round(t*1.e6) for t in r['step_ms']]
    first=round(r['first_ms']*1.e6)
    if first<1 or any(n<1 for n in ns) or len(ns)!=r['generated']-1:raise ValueError('invalid timestamps')
    if not math.isclose((first+sum(ns))*1.e-9,r['seconds'],abs_tol=1.e-12):raise ValueError('timer consistency')
    return dict(first_ns=first,steps_ns=ns,**{k:r[k] for k in ('batch','prompt','stopped','start','end',
        'input_sha256','output_sha256','allocated') if k in r})

def worker(w):
    return dict(load_time=w['load_time'],all_memory=w['all_memory'],before=w['before'],loaded=w['loaded'],
        **{kind:list(map(compact,w[kind])) for kind in ('warmup','measured')})

def stats(data):
    a=sorted(data)
    if not a:return None
    h=(len(a)-1)*.95
    lo=math.floor(h)
    p=a[lo]+(a[math.ceil(h)]-a[lo])*(h-lo)
    return dict(median=statistics.median(a),mean=statistics.mean(a),min=min(a),max=max(a),
                sd=statistics.stdev(a) if len(a)>1 else None,p95=p)

def reaggregate(workers):
    times=[]
    measures=defaultdict(list)
    hashes=set()
    for trial in zip(*(w['measured'] for w in workers),strict=True):
        span=max(t['end'] for t in trial)-min(t['start'] for t in trial)
        total=0
        for t in trial:
            steps=t['steps_ns']
            batch=t['batch']
            count=1+len(steps)
            total+=count*batch
            elapsed=t['first_ns']+sum(steps)
            if t['end']-t['start']<elapsed:raise ValueError('inconsistent wall time')
            measures['seconds'].append(elapsed/1.e9)
            measures['generated'].append(count)
            measures['first_ms'].append(t['first_ns']/1.e6)
            measures['prefill_tps'].append(batch*t['prompt']*1.e9/t['first_ns'])
            if steps:measures['decode_tps'].append(batch*len(steps)*1.e9/sum(steps))
            measures['step_ms'].extend(s/1.e6 for s in steps)
            hashes.add(t['output_sha256'])
        times.append(total*1.e9/span)
    for k in ('step_ms','decode_tps'):measures.setdefault(k,[])
    return dict(replicas=len(workers),repeats=len(times),cold_load_s=[w['load_time'] for w in workers],
        response_hashes=len(hashes),aggregate_end_to_end_tps=stats(times),**{k:stats(a) for k,a in measures.items()})

def compare(x,y):
    if isinstance(x,dict):
        if x.keys()!=y.keys():raise ValueError('missing statistics')
        for k in x:compare(x[k],y[k])
    elif isinstance(x,(int,float)):
        if not math.isclose(x,y,rel_tol=1.e-9,abs_tol=1.e-10):raise ValueError((x,y))
    elif x!=y:raise ValueError('summary')

def validate(row,d):
    spec=d['spec']
    if digest(spec)!=row['id'] or any(spec[k]!=row[k] for k in
            ('runtime','topology','batch','label','backend','length','natural','artifact')):
        raise ValueError('changed experiment')
    sequence=d['workers']
    if len(sequence)!=(2 if spec['topology']=='replicas' else 1):raise ValueError('replicas')
    for w in sequence:
        if len(w['warmup'])!=2 or len(w['measured'])!=7:raise ValueError('repeat coverage')
        for t in chain(w['measured'],w['warmup']):
            if t['input_sha256']!=row['input_sha256'] or t['batch']!=spec['batch']:raise ValueError('common workload')
            if not spec['natural'] and (len(t['steps_ns'])!=127 or t['prompt']!=spec['length']):raise ValueError('length')
    compare(reaggregate(sequence),row['summary'])

def export_one(row):
    root=Path('.local/timing')/row['id']
    data=(root/'result.json').read_bytes()
    receipt=json.loads((root/'receipt.json').read_bytes())
    if receipt!=dict(sha256=hashlib.sha256(data).hexdigest(),spec=row['id']):raise ValueError('receipt')
    record=json.loads(data)
    d=dict(spec=record['spec'],idle=record['initial_device_state'],sha256=receipt['sha256'],
           workers=list(map(worker,record['workers'])))
    validate(row,d)
    return d

def run(name,write):
    if Path(name).name!=name:raise ValueError('use a report stem')
    info=json.loads((REPORT/(name+'.json')).read_bytes())
    out=REPORT/'traces'/name
    if write:out.mkdir(exist_ok=True,parents=True)
    buf=bytearray()
    inputs={}
    seen=set()
    docs=0
    def flush(i):
        p=out/f'{i:03}.jsonl'
        if write and not p.exists():
            tmp=p.with_suffix('.partial')
            tmp.write_bytes(buf)
            tmp.replace(p)
        if p.read_bytes()!=buf:raise ValueError('changed trial record')
        buf.clear()
    def streams():
        for p in sorted(out.glob('*.jsonl')):
            with p.open('rb') as f:yield from map(json.loads,f)
    records=map(export_one,info['rows']) if write else streams()
    for row,d in zip(info['rows'],records,strict=True):
        if row['order']!=len(seen) or row['id'] in seen:raise ValueError('schedule order')
        seen.add(row['id'])
        key=(row['batch'],row['length'],row['natural'])
        if inputs.setdefault(key,row['input_sha256'])!=row['input_sha256']:raise ValueError('input changed')
        if not write:validate(row,d)
        chunk=encode(d)+b'\n'
        if len(buf)+len(chunk)>4*2**20:
            flush(docs)
            docs+=1
        buf.extend(chunk)
    if not seen:raise ValueError('empty schedule')
    flush(docs)
    if len(list(out.glob('*.jsonl')))!=docs+1:raise ValueError('trial file count')
    print(name,len(seen),'case summaries reproduced from integer timings')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',action='store_true')
    p.add_argument('reports',nargs='+')
    args=p.parse_args()
    for name in args.reports:run(name,args.export)
