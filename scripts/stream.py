"""Rate-specific streaming runs for large or extended calibrations. Reverify before reuse."""
from pathlib import Path
import gc,sys,time
import torch
from scripts.adaptive import configure
from walshlm.queue import launch,atomic,read,sha,Run
from walshlm.selector_index import position
from walshlm.dev import run as score

def plan(key,**recipe):
    cfg=configure(key,**recipe)
    cfg.update(job='streamed',snapshot_every=6)
    cfg['dependencies']+=['walshlm/adaptive.py','walshlm/selector_index.py']
    if cfg.get('shortlist'):cfg['dependencies'].append(str(position(cfg['shortlist'])))
    return cfg

def process(key,stage,j,recipe):
    dest=Path('.local/grid')/key/stage/(stage+f'-{j:03}.json')
    start=time.time()
    cfg=plan(key,**recipe)
    run=launch(cfg)
    rid=run.path.name
    print('start',key,stage,j,rid,recipe,flush=True)
    file=Path('results/dev/fitted')/key/(rid+'.json')
    if dest.exists():
        r=read(dest)
        if r['id']!=rid or r['recipe']!=recipe or r['result_sha']!=sha(file):raise ValueError('incompatible run')
        run.verify(True)
        if sha(Path('.local/fitted')/key/rid/'packed.safetensors')!=read(file)['artifact']:raise ValueError('artifact')
        return rid
    run.execute()
    run.verify(True)
    gc.collect()
    torch.cuda.empty_cache()
    if 'layers' in cfg:return rid
    score(key,[rid],experiment='fitted')
    d=read(file)
    atomic(dest,dict(id=rid,recipe=recipe,start=start,finish=time.time(),result_sha=sha(file),
        primary=d['primary'],total=d['total']))
    print('scored',stage,j,rid,d['primary'],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return rid

def probe(key):
    stats=[]
    if '135M' in key:
        for index in (0,5,6,7):
            row=read(Path('.local/grid')/key/'cross'/f'cross-{index:02}.json')
            cfg=row['recipe']
            rid=process(key,'probe',index,dict(**cfg,depth=1))
            old=Run(Path('.local/runs')/row['id'])
            new=Run(Path('.local/runs')/rid)
            u,v=[read(r.path/'u-00000000.json') for r in (old,new)]
            for field in ('student_sha','teacher_sha'):
                if u['metrics'][field]!=v['metrics'][field]:raise ValueError((index,field))
            if u['sha256']!=v['sha256']:
                old.done=[u]
                new.done=[v]
                left,right=old.load(),new.load()
                if left.keys()!=right.keys() or any(not torch.equal(p,right[k]) for k,p in left.items()):
                    raise ValueError('packed')
            stats.append(dict(reference=row['id'],id=rid,layer=0,mode=cfg['mode'],payload=v['sha256'],
                peak=v['metrics']['peak'],seconds=v['metrics']['seconds']))
    else:
        rid=process(key,'probe',0,dict(mode='nv',a=1,b=1,mix=1.,depth=1))
        v=read(Path('.local/runs')/rid/'u-00000000.json')
        stats.append(dict(id=rid,layer=0,mode='nv',payload=v['sha256'],metrics=v['metrics']))
    atomic(Path('results')/('stream-probe-'+key+'.json'),stats)
    print(key,'probe passed',len(stats),flush=True)

if __name__=='__main__':
    for key in sys.argv[1:]:probe(key)

