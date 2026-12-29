"""Verify completed scans in completion order with at most one disk-heavy reader."""
from pathlib import Path
import sys,time,os,fcntl
from walshlm.queue import Run,atomic,read,sha,ident
from walshlm.selector_index import prepare,position

def schedule(ids):
    pending={rid:Run(Path('.local/runs')/rid) for rid in ids}
    for rid,r in pending.items():
        if r.cfg['job']!='shortlist' or r.cfg['left']!=256:raise ValueError(rid)
    with Path('.local/selector-index.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending:
            if Path('.local/STOP').exists():return
            for rid,r in list(pending.items()):
                if not (r.path/'complete.json').exists():
                    status=r.status()
                    if status['state']=='inspect' or status['state']=='resumable':
                        print('needs inspection',status,flush=True)
                    continue
                key=r.cfg['checkpoint']
                public=Path('results')/('selector-index-'+key+'.json')
                if not position(rid).exists() or not public.exists():prepare(rid)
                info=read(public)
                end=read(r.path/'complete.json')
                if (info['id']!=rid or info['index']!=sha(position(rid)) or info['source_manifest']!=end['manifest']):
                    raise ValueError('incompatible index')
                units=[read(f) for f in sorted(r.path.glob('u-*.json'))]
                if ident(units)!=end['manifest']:raise ValueError('manifest')
                starts=[e for e in map(__import__('json').loads,(r.path/'events.jsonl').read_text().splitlines()) if e['event']=='start']
                if end['result']['groups']!=read(Path('results')/('source-'+key+'.json'))['groups']:raise ValueError('coverage')
                log=dict(checkpoint=key,run=rid,manifest=end['manifest'],coverage=end['result'],tiles=len(units),
                    devices=[e['device'] for e in starts],seconds_including_restarts=end['time']-starts[0]['time'],
                    seconds_timed=sum(v['metrics']['seconds'] for v in units),
                    peak=max(v['metrics']['peak'] for v in units),selectors=65536,keep=r.cfg['keep'],
                    bytes_by_mode=info['bytes_by_mode'])
                atomic(Path('results')/('search-complete-'+key+'.json'),log)
                print('verified',log,flush=True)
                del pending[rid]
            if pending:time.sleep(30)
if __name__=='__main__':schedule(sys.argv[1:])
