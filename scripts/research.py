"""Resumable round-two fits, plus the required extra calibration controls."""
from pathlib import Path
import sys,time,os,fcntl
from scripts.recheck import process
from scripts.adaptive import recipes as controls
from walshlm.queue import atomic,read,sha

def second(key):
    for treatment in [dict(mix=1.,radial=True),dict(mix=1.,nonlinear=True)]+(
        [dict(mix=0.,weight=w) for w in ('attention','shuffled')] if key.endswith('Instruct') else []):
        for mode in ('nv','w2','pair','w4'):
            yield dict(mode=mode,**treatment)

def wait_for(key):
    screen=Path('results')/('horizon-'+key+'.json')
    grid=Path('.local/grid')/key/'r1'
    if not screen.exists() or len(list(grid.glob('r1-*.json')))!=9:return False
    if len(read(screen)['rows'])!=(84 if key.endswith('Instruct') else 48):raise ValueError('incomplete replay')
    for f in grid.glob('r1-*.json'):
        m=read(f)
        if sha(Path('results/dev/fitted')/key/(m['id']+'.json'))!=m['result_sha']:raise ValueError('incomplete r1')
    return True

def main(keys):
    for key in keys:
        if key not in ('SmolLM2-135M','SmolLM2-135M-Instruct'):raise ValueError(key)
    folder=Path('.local/logs')
    device=os.environ['ROCR_VISIBLE_DEVICES']
    with (folder/f'research-{device}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for stage in ('r2','chat-extra','context','objective-extra'):
            jobs={key:list(second(key) if stage=='r2' else controls(key,stage)) for key in keys
                  if stage!='chat-extra' or key.endswith('Instruct')}
            if not jobs:continue
            for i in range(max(map(len,jobs.values()))):
                for key,work in jobs.items():
                    if i>=len(work):continue
                    if i==0 and stage=='r2':
                        print('checking screen and first round',key,flush=True)
                        while not wait_for(key):
                            if Path('.local/STOP').exists():return
                            time.sleep(20)
                    if Path('.local/STOP').exists():return
                    atomic(folder/f'research-{device}.json',dict(key=key,index=i,stage=stage,time=time.time()))
                    process(key,stage,i,work[i])
            print('verified',stage,keys,flush=True)
        atomic(folder/f'research-{device}.json',dict(time=time.time(),keys=keys,status='complete'))

if __name__=='__main__':main(sys.argv[1:])

