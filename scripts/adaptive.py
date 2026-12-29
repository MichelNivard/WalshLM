"""Launch isolated post-pilot jobs. Stage names and solver settings are part of the run ledger."""
from pathlib import Path
import sys,time,gc,os,traceback
import torch
from scripts.trial import plan,trial
from walshlm.queue import launch,atomic,read,sha

def configure(key,mode,variant='default',direction='nearest',radial=False,nonlinear=False,**kw):
    cfg=plan(key,'nv' if mode=='d4x' else mode,**kw)
    cfg.update(job='adaptive',mode=mode,variant=variant,direction=direction,radial=radial,nonlinear=nonlinear)
    deps=cfg['dependencies']
    deps.extend('walshlm/'+s+'.py' for s in ('train','refine','objectives','variants','vector_screen'))
    extra=[]
    if variant in ('short','long','segmented','continuations'):
        extra.append('long' if variant=='segmented' else variant)
    if max(cfg['A'],cfg['B'])>32:extra.append('extension')
    for s in extra:
        for ext in ('.npy','.json'):deps.append(str(Path('.local/variants')/key/(s+ext)))
    if variant=='mixed':
        prose=Path('.local/splits')/key.removesuffix('-Instruct')/('cal-base-'+str(cfg['seed']))
        deps.extend([str(prose.with_suffix(ext)) for ext in ('.json','.npy')])
    return cfg

def experiment(key,stage,index,**recipe):
    dest=Path('.local/grid')/key/stage/(stage+f'-{index:03}.json')
    start=time.time()
    cfg=configure(key,**recipe)
    if dest.exists():
        rec=read(dest)
        f=Path('results/dev/fitted')/key/(rec['id']+'.json')
        if rec['recipe']!=recipe or rec['result_sha']!=sha(f):raise ValueError('incompatible existing experiment')
        r=launch(cfg)
        if rec['id']!=r.path.name:raise ValueError('stale code or data')
        r.verify(True)
        return rec['id']
    rid=trial(cfg)
    f=Path('results/dev/fitted')/key/(rid+'.json')
    score=read(f)
    atomic(dest,dict(id=rid,recipe=recipe,start=start,finish=time.time(),result_sha=sha(f),
                     primary=score['primary'],total=score['total']))
    print('scored',stage,index,rid,score['primary'],flush=True)
    return rid

def recipes(key,stage):
    chat=key.endswith('Instruct')
    if stage=='r1':
        # The 128-way comparator is already in cross. NV is independent of the Walsh list length.
        for mode in ('w4','pair','w2'):
            yield dict(mode=mode,keep=32,mix=float(mode!='w4'))
        for mode in ('nv','w4','pair','w2'):
            for mix in ((0.,1.) if mode=='nv' else (float(mode!='w4'),)):
                yield dict(mode=mode,direction='repair',mix=mix)
        yield dict(mode='d4x',keep=32,mix=1.)
    elif stage=='objective-extra':
        for mode in ('nv','w4','pair','w2'):
            for damp in (0.,.001,.01):
                for shrink in (0.,.1):
                    if not (damp or shrink):continue
                    yield dict(mode=mode,damp=damp,shrink=shrink,mix=1.)
    elif stage=='context':
        for variant in (('long','segmented') if chat else ('short','long','segmented')):
            for mode in ('nv','w4','pair','w2'):yield dict(mode=mode,variant=variant,mix=1.)
    elif stage=='chat-extra' and chat:
        for variant in ('mixed','continuations'):
            for mode in ('nv','w4','pair','w2'):yield dict(mode=mode,variant=variant)
    else:raise ValueError(stage)

def main(key,stage):
    for j,c in enumerate(recipes(key,stage)):
        if Path('.local/STOP').exists():raise SystemExit('stop requested')
        print('start',key,stage,j,c,flush=True)
        experiment(key,stage,j,**c)
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':main(*sys.argv[1:])
