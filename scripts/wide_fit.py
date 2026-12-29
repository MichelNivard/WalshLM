"""Fit and independently score both range treatments. Preserve per-layer restarts."""
from pathlib import Path
import gc,sys,time
import torch
from scripts.recheck import plan as configure
from scripts.offload_score import run as score
from walshlm.queue import launch,atomic,read,sha
from walshlm.loader import RANGED

def plan(key,recipe):
    fmt=recipe['mode']
    if fmt not in RANGED:raise ValueError(fmt)
    cfg=configure(key,dict(recipe,mode=fmt.split('-')[0]))
    cfg.update(job='ranged',mode=fmt)
    for name in ('streamed','guarded','wide','widestep','variable','page','pagestep','ratefit','screen','loader'):
        f='walshlm/'+name+'.py'
        if f not in cfg['dependencies']:cfg['dependencies'].append(f)
    return cfg

def process(key,stage,j,recipe):
    cfg=plan(key,recipe)
    dest=Path('.local/grid')/key/stage/(stage+f'-{j:03}.json')
    start=time.time()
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

def validate(key,kind):
    report=Path('results')/(kind+'-gpu-'+key+'.json')
    result=read(report)
    if (result['key']!=key or len(result['rows'])!=(162 if kind=='wide' else 36) or
        any(sha(p)!=v for p,v in result['code'].items())):raise ValueError('stale or absent range screen')
    if kind=='wide' and any(r['regret']>.001 for r in result['rows']):raise ValueError('selector regret')

def anchor(key,mix):
    small='135M' in key
    stage='cross' if small else 'anchor'
    tag=f'{4*int(mix):02}' if small else f'{int(not mix):03}'
    r=read(Path('.local/grid')/key/stage/(stage+'-'+tag+'.json'))
    if (r['recipe']!=dict(mode='nv',a=1,b=1,mix=mix) or
        sha(Path('results/dev/fitted')/key/(r['id']+'.json'))!=r['result_sha']):raise ValueError('matched control')

def launch_trials(kind,keys,probe=False):
    for key in keys:validate(key,kind)
    for j,mode in enumerate(('w4','pair','w2')):
        mix=float(mode!='w4')
        for key in keys:
            if Path('.local/STOP').exists():return
            anchor(key,mix)
            recipe=dict(mode=mode+'-'+kind,a=1,b=1,mix=mix)
            if probe:recipe.update(depth=1)
            process(key,kind+'-probe' if probe else kind,j,recipe)

if __name__=='__main__':
    launch_trials(sys.argv[1],[s for s in sys.argv[2:] if s!='--probe'],'--probe' in sys.argv)
