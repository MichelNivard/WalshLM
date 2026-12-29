"""Large-model transfer and pilot controls. Each checkpoint has a private selector index and teacher."""
from pathlib import Path
import gc,sys,time,fcntl
import torch
from scripts.recheck import process
from scripts.transfer_screen import run as screen
from walshlm.queue import read,sha,atomic

def treatments(key):
    # Raw w4 and angular pair/w2 first, then the competing objective and the prose contrast.
    for flip in (False,True):
        for mode in ('w4','pair','w2'):
            yield dict(mode=mode,a=1,b=1,mix=float((mode!='w4')^flip))
    if key.endswith('Instruct'):
        for mode in ('w4','pair','w2'):
            yield dict(mode=mode,a=1,b=1,mix=0.,prose=True)

def wait(condition):
    while not condition():
        if Path('.local/STOP').exists():raise SystemExit('stop requested')
        time.sleep(20)

def check(key):
    audit=read(Path('results')/('search-complete-'+key+'.json'))
    if audit['coverage']['groups']!=50331648 or audit['keep']!=128:raise ValueError('incomplete search')
    dst=Path('results')/('transfer-'+key+'.json')
    if not dst.exists():screen(key)
    out=read(dst)
    if (out['spec']['shortlist']!=audit['run'] or len(out['records'])!=66 or
        any(sha(p)!=v for p,v in out['spec']['code'].items())):raise ValueError('stale screen')
    if any(r['cal']<0 or r['dev']<0 for r in out['records']):raise ValueError('nonpositive residual')
    gc.collect()
    torch.cuda.empty_cache()

def schedule(keys,screen_only=False):
    for key in keys:
        if key not in ('SmolLM2-1.7B','SmolLM2-1.7B-Instruct'):raise ValueError(key)
    with Path('.local/promote.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key in keys:
            print('waiting for verified index',key,flush=True)
            wait(lambda:(Path('results')/('search-complete-'+key+'.json')).exists())
            check(key)
            print('screen verified',key,flush=True)
        if screen_only:return
        jobs={key:list(treatments(key)) for key in keys}
        for j in range(max(map(len,jobs.values()))):
            for key,work in jobs.items():
                if j>=len(work):continue
                if Path('.local/STOP').exists():return
                ctrl=3 if work[j].get('prose') else int(not work[j]['mix'])
                path=Path('.local/grid')/key/'anchor'/f'anchor-{ctrl:03}.json'
                wait(path.exists)
                r=read(path)
                if (r['recipe']!=dict(work[j],mode='nv') or
                    sha(Path('results/dev/fitted')/key/(r['id']+'.json'))!=r['result_sha']):
                    raise ValueError('matched control')
                process(key,'pilot',j,work[j])
    print('large pilot controls complete',keys,flush=True)

if __name__=='__main__':schedule([k for k in sys.argv[1:] if k!='--screen-only'],'--screen-only' in sys.argv)

