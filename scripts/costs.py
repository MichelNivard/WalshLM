"""Separate summed fit times, concurrent intervals and per-layer wall timers."""
from collections import defaultdict,Counter
import json
from pathlib import Path
from walshlm.queue import atomic,ident,read,sha

def span(pairs):
    end=total=0.
    for a,b in sorted(pairs):
        if not b>=a>=0:raise ValueError('bad timer')
        total+=max(0.,b-max(a,end))
        end=max(b,end)
    return total

def build():
    index=Path('results/registry.json')
    registry=read(index)
    rows={}
    intervals=defaultdict(list)
    for rid,row in registry.items():
        root=Path('.local/runs')/rid
        records=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
        starts=[r for r in records if r['event']=='start']
        terminal=read(root/'complete.json')
        units=[{k:v for k,v in x.items() if k not in ('event','pid')} for x in records if x['event']=='commit']
        if ident(units)!=row['manifest']:
            units=[read(p) for p in sorted(root.glob('u-*.json'))]
            if ident(units)!=row['manifest']:raise ValueError('bad layer ledger')
        if len(units)!=row['layers'] or terminal['result']['file_sha']!=row['artifact_sha256']:raise ValueError('incomplete')
        a=starts[0]['time']
        b=terminal['time']
        if b-a!=row['seconds']:raise ValueError('elapsed time')
        ids={s['device'] for s in starts}
        if len(ids)!=1:raise ValueError('device migration requires split intervals')
        card,=ids
        intervals[card].append((a,b))
        calls=Counter()
        seconds=[]
        for u in units:
            stats=u['metrics']
            seconds.append(stats['seconds'])
            for k,v in stats['details'].items():
                if k.endswith('.seconds'):calls[k.removesuffix('.seconds')]+=v
        rows[rid]=dict(card=card,starts=len(starts),resumed_at=[s['completed'] for s in starts[1:]],
            exceptions=sum(s['event']=='error' for s in records),start=a,elapsed_s=b-a,
            layer_s=seconds,projection_s=dict(calls),superseded=row['superseded'])
    t0=min(r['start'] for r in rows.values())
    for r in rows.values():r['start']-=t0
    data=dict(input_sha=sha(index),runs=rows,
        fit_elapsed_s=sum(r['elapsed_s'] for r in rows.values()),
        excluded_elapsed_s=sum(r['elapsed_s'] for r in rows.values() if r['superseded']),
        fit_union_s=span([t for ts in intervals.values() for t in ts]),
        fit_union_per_device_s={k:span(v) for k,v in intervals.items()},
        note='Wall timers include device sharing, I/O, pauses and any restart gap. Intervals end at completed packing. Search and development scoring are separate. A union removes overlap but does not estimate GPU utilization. Layer and projection timers are nested. Missing projection timers are unavailable.')
    atomic(Path('results/fit-time.json'),data)
    print(len(rows),'fits',round(data['fit_elapsed_s']),round(data['fit_union_s']),data['fit_union_per_device_s'])
if __name__=='__main__':build()
