"""Independently refit a treatment on a new draw or another checkpoint. Never transfer learned tensors."""
from pathlib import Path
import sys,time,gc,fcntl
import torch
from scripts import candidates as c,recheck,wide_fit,offload_score
from walshlm.queue import launch,atomic,read,sha,ident,Run
from walshlm.loader import RANGED

def recipe(sig,seed):
    opts=dict(sig)
    for k in ('kl','window','sweep'):opts.pop(k)
    opts.update(seed=seed,a=opts.pop('A'),b=opts.pop('B'),weight=opts.pop('weighting'))
    if opts['mode']=='nv':opts['keep']=128
    return opts

def lookup(key,sig,seed):
    item=c.gather(key).get(ident(sig))
    if not item or seed not in item['runs']:return None
    if not item['eligible']:raise ValueError('overshoot')
    rid=item['runs'][seed]
    root=Path('.local/runs')/rid
    saved=Run(root)
    saved.verify(True)
    binary=Path('.local/fitted')/key/rid/'packed.safetensors'
    if sha(binary)!=item['scores'][seed]['artifact']:raise ValueError('stale artifact')
    return rid

def ensure(key,sig,seed,stage='replicate'):
    # Hold the treatment lock through scoring and the atomic publication of its grid record.
    # A worker arriving during an existing draw re-verifies it on wakeup.
    locks=Path('.local/draw-locks')
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/(ident([key,sig,seed])+'.lock')).open('a') as lock:
        while True:
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:time.sleep(3)
            else:break
        return _exclusive(key,sig,seed,stage)

def _exclusive(key,sig,seed,stage):
    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
    if key not in c.KEYS or seed not in ([1729,3253,5051] if '135M' in key else [1729,3253]):
        raise ValueError('study seed')
    prior=lookup(key,sig,seed)
    if prior:return prior
    if not key.endswith('Instruct') and (sig['prose'] or sig['weighting']!='uniform' or
        sig['variant'] in ('continuations','mixed')):raise ValueError('chat-only treatment')
    opts=recipe(sig,seed)
    if sig['window'] is not None:
        from scripts.multilayer import plan
        warm=dict(sig,window=None,kl=None,sweep=None,nonlinear=False)
        prefix=ensure(key,warm,seed,stage)
        cfg=plan(key,sig['mode'],sig['window'],sig['kl'],seed=seed,precursor=prefix)
    elif sig['mode'] in RANGED:cfg=wide_fit.plan(key,opts)
    else:
        from walshlm.auxfit import plan as auxplan
        cfg=auxplan(recheck.plan(key,opts))
    if c.signature(cfg)!=sig:raise ValueError('treatment drift')
    task=ident([key,sig,seed])
    dest=Path('.local/grid')/key/stage/(stage+'-'+task+'.json')
    start=time.time()
    if max(sig['A'],sig['B'])>=32:
        from scripts.trajectory import capacity
        capacity(max(sig['A'],sig['B']))
    run=launch(cfg)
    rid=run.path.name
    print('independent fit',key,seed,rid,sig,flush=True)
    run.execute()
    run.verify(True)
    gc.collect()
    torch.cuda.empty_cache()
    offload_score.run(key,[rid])
    file=Path('results/dev/fitted')/key/(rid+'.json')
    d=read(file)
    atomic(dest,dict(id=rid,recipe=opts,start=start,finish=time.time(),result_sha=sha(file),
        primary=d['primary'],total=d['total']))
    print('scored',stage,key,seed,rid,d['primary'],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return rid

def matched(key,sig,seed,stage='replicate'):
    ctrl=ensure(key,c.counterpart(sig),seed,stage)
    rid=ctrl if sig['mode']=='nv' else ensure(key,sig,seed,stage)
    return dict(control=ctrl,candidate=rid)

def short(keys):
    for mode in ('w4','pair','w2'):
        for key in keys:
            if '1.7B' not in key:raise ValueError('large model')
            sig=c.signature(dict(mode=mode,keep=32,mix=float(mode!='w4')))
            matched(key,sig,1729,'short')

def repeat(file):
    panel=read(file)
    key=panel['key']
    if key not in c.KEYS:raise ValueError('checkpoint')
    dest=Path('.local/panels')/(ident(panel)+'.json')
    results={}
    for seed in panel['seeds']:
        for sig in panel['treatments']:
            row=matched(key,sig,seed)
            results.setdefault(ident(sig),{})[str(seed)]=row
    atomic(dest,dict(panel=panel,results=results))
    print('panel done',dest.name,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='short':
        with Path('.local/replicate.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            short(sys.argv[2:])
    elif sys.argv[1]=='panel':
        for p in sys.argv[2:]:
            path=Path(p)
            key=read(path)['key']
            if key not in c.KEYS:raise ValueError('checkpoint')
            with Path('.local/replicate-'+key+'.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                repeat(path)
    else:raise ValueError('expected short or panel')
