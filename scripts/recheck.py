"""Route fits through the corrected split whenever a replaced row would be used."""
from pathlib import Path
import gc,sys,time
import torch
from scripts import stream
from walshlm import guarded
from walshlm.queue import launch,atomic,read,sha
from walshlm.dev import run as score

KEY='SmolLM2-135M-Instruct'
EXCLUDED=Path('results/superseded.json')

def plan(key,recipe):
    cfg=stream.plan(key,**recipe)
    if cfg['prose'] or cfg['variant']!='default' or not key.endswith('-Instruct'):return cfg
    names=guarded.files(key,cfg['seed'],8192*max(cfg['A'],cfg['B']))
    if names:
        cfg.update(job='filtered',filtered=names)
        cfg['dependencies']+=['walshlm/streamed.py','walshlm/guarded.py','results/extra-clean.json',
                              'results/clean-'+key+'.json']
        for k in names:
            cfg['dependencies'].extend(str(guarded.directory(key)/(k+ext)) for ext in ('.npy','.json'))
    return cfg

def process(key,stage,j,recipe):
    cfg=plan(key,recipe)
    if cfg['job']=='streamed':return stream.process(key,stage,j,recipe)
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

def mark():
    records={}
    for path in sorted(Path('.local/grid').glob('*/*/*.json')):
        entry=read(path)
        key=path.parents[1].name
        if not key.endswith('-Instruct'):continue
        cfg=read(Path('.local/runs')/entry['id']/'spec.json')['config']
        if cfg.get('filtered') or cfg.get('variant','default')!='default' or cfg.get('prose'):continue
        n=8192*max(cfg['A'],cfg['B'])
        if guarded.files(key,cfg['seed'],n):
            if key!=KEY or path.parent.name!='cross':raise ValueError('unexpected superseded run '+entry['id'])
            records[entry['id']]=dict(key=key,index=int(path.stem.split('-')[-1]),input_tokens=n,
                reason='Ten-word overlap with MT-Bench reference answer in the original calibration draw')
    if len(records)!=24:raise ValueError(len(records))
    if EXCLUDED.exists() and read(EXCLUDED)!=records:raise ValueError('changed scope')
    atomic(EXCLUDED,records)
    print(len(records),'superseded runs')

def main():
    mark()
    if '--mark' in sys.argv:return
    if read(Path('results/extra-clean.json'))['matches']!=0:raise ValueError('overlap')
    for j in range(8,32):
        if Path('.local/STOP').exists():raise SystemExit('stop requested')
        original=read(Path('.local/grid')/KEY/'cross'/f'cross-{j:02}.json')
        assert read(EXCLUDED)[original['id']]['index']==j
        recipe=original['recipe']
        if '--probe' in sys.argv:
            if j in (8,9):process(KEY,'filtered-probe',j,dict(**recipe,depth=1))
        else:process(KEY,'recheck',j,recipe)

if __name__=='__main__':main()

