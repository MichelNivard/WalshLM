"""After the small dialogue panel finishes, use that card for outstanding large dialogue repeats."""
from pathlib import Path
import os,sys,fcntl
from scripts.follow import BIG,SMALL,wait_for,run,stop

ROOT=Path('.local/panels')
KEY=BIG[1]

def next_trial(panel,entries,ident,counterpart):
    if panel['key']!=KEY or panel['seeds']!=[1729,3253]:raise ValueError('scope')
    pending={}
    for sig in panel['treatments']:
        for t in (counterpart(sig),sig):
            sid=ident(t)
            observed=entries[sid]
            if (not observed['eligible'] or t!=observed['method'] or
                observed['runs'][1729]!=panel['release_runs'][sid]):raise ValueError('changed panel')
            if 3253 not in observed['runs']:pending[sid]=t
    # Reserve the leading jobs for the regular panel worker. The per-task lock covers a late collision.
    if len(pending)<3:return None
    return next(reversed(pending.items()))

def spare():
    import torch
    from scripts.candidates import gather,counterpart
    from scripts.replicate import ensure
    from walshlm.queue import read,ident
    if torch.cuda.device_count()!=1:raise ValueError('GPU count')
    with (ROOT/'spare-repeat.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel=read(ROOT/(KEY+'.json'))
        def choice():return next_trial(panel,gather(KEY),ident,counterpart)
        while True:
            stop()
            if Path('configs/locked.json').exists():raise ValueError('frozen')
            planned=choice()
            if planned is None:break
            wait_for('memory for spare draw',lambda:torch.cuda.mem_get_info()[0]>=13*2**30 and
                int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=10*1024**2)
            if choice()!=planned:continue
            sid,t=planned
            print('tail draw',sid,t['mode'],t['A'],t['weighting'],flush=True)
            rid=ensure(KEY,t,3253)
            print('verified spare draw',sid,rid,flush=True)
    print('complete spare repeats',flush=True)

def main():
    if os.getenv('ROCR_VISIBLE_DEVICES')!='0':raise ValueError('select GPU 0')
    if sys.argv[1:]==['execute']:return spare()
    if sys.argv[1:]!=['after-small']:raise ValueError('action')
    wait_for('completed small dialogue draws',lambda:(ROOT/(SMALL[1]+'-verified.json')).exists())
    wait_for('large dialogue shortlist',lambda:(ROOT/(KEY+'.json')).exists())
    if not (ROOT/(KEY+'-verified.json')).exists():run('card1',15,'draw_parallel','execute')
if __name__=='__main__':main()
