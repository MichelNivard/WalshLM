"""Reproduce the two NVFP4 references directly, without running a Walsh search."""
import argparse
from pathlib import Path
from evaluation.freeze import KEYS,FROZEN,path,source,packed,same
from walshlm.queue import atomic,read,sha,ident,launch,snapshot,Run

INDEX=Path('configs/nvfp4.json')
TRIAL=Path('.local/preflight-controls.json')
REGISTRY=Path('results/registry.json')
JOBS={'train','adaptive','streamed','filtered','multilayer','auxfit'}

def specification(key,rid,reg,deps):
    row=reg[rid]
    c=row['config']
    if (c['mode']!='nv' or c['key']!=key or c['job'] not in JOBS or c['seed']!=1729 or
        row['superseded'] or 'shortlist' in c or 'layers' in c):
        raise ValueError('invalid calibration')
    if any(Path(p).is_absolute() or '..' in Path(p).parts or Path(p).parts[0] not in
           {'configs','results','walshlm','@'} for p in deps):
        raise ValueError('invalid input path')
    cfg=dict(c,source=str(Path('.local/models')/key),dependencies=[p.replace('@/','.local/',1) for p in deps])
    return cfg

def expected(key,pilot,reg):
    if not pilot:
        entries=read(FROZEN)['boards'][key]['methods']
        return {k:v for k,v in entries.items() if v.get('mode')=='nv'}
    names=['cross-00'] if '135M' in key else ['anchor-001']
    if key=='SmolLM2-135M-Instruct':names.append('recheck-008')
    entries={'original':packed(key)}
    for label in names:
        rid,=[r for r,o in reg.items() if o['config']['key']==key and o['experiment']==label]
        entries[label]=packed(key,rid)
    return entries

def record(pilot=False):
    reg=read(REGISTRY)
    catalog={}
    for key in KEYS:
        rows=expected(key,pilot,reg)
        if 'original' not in rows or (not pilot and not {'matched','strongest'}<=set(rows)):
            raise ValueError('incomplete controls')
        deps={}
        def add(rid):
            if rid in deps:return
            cfg=Run(Path('.local/runs')/rid).cfg
            names=[p.replace('.local/','@/',1) for p in cfg['dependencies']]
            if specification(key,rid,reg,names)!=cfg:raise ValueError('registry mismatch')
            if 'precursor' in cfg:add(cfg['precursor'])
            deps[rid]=names
        for row in rows.values():
            if row.get('run'):add(row['run'])
        print(key,len(rows),len(deps),flush=True)
        catalog[key]=dict(entries=rows,inputs=deps)
    dest=TRIAL if pilot else INDEX
    if dest.exists() and read(dest)!=catalog:raise ValueError('preserve existing controls')
    atomic(dest,catalog)

def check(root,hashes):
    if any(Path(k).name!=k for k in hashes):raise ValueError('bad filename')
    same(str(root),{root/k:h for k,h in hashes.items()})
    if {p.name for p in root.iterdir()}!=set(hashes):raise ValueError('unaccounted file')
    meta=read(root/'walshlm.json')
    if meta['mode']!='nv' or meta['sha256']!={k:v for k,v in hashes.items() if k!='walshlm.json'}:
        raise ValueError('NVFP4 manifest')

def reproduce(action,key,pilot=False,labels=()):
    catalog=read(TRIAL if pilot else INDEX)[key]
    reg=read(REGISTRY)
    if not pilot and catalog['entries']!=expected(key,False,reg):raise ValueError('changed selection')
    if not pilot and source(key)!=read(FROZEN)['boards'][key]['methods']['bf16']:raise ValueError('source')
    completed=set()
    def resolve(rid):
        if rid in completed:return
        cfg=specification(key,rid,reg,catalog['inputs'][rid])
        if 'precursor' in cfg:resolve(cfg['precursor'])
        spec=snapshot(cfg)
        if ident(spec)!=rid:
            raise ValueError('calibration inputs, code or Python version differ from '+rid)
        if action=='build':
            from walshlm.queue import BASE
            run=launch(cfg)
            if run.path!=BASE/rid:raise ValueError('changed inputs')
            run.execute()
        else:run=Run(Path('.local/runs')/rid)
        run.verify(True)
        digest=sha(Path('.local/fitted')/key/rid/'packed.safetensors')
        if digest!=reg[rid]['artifact_sha256'] or digest!=read(run.path/'complete.json')['result']['file_sha']:
            raise ValueError('reconstructed bytes differ for '+rid)
        completed.add(rid)
    for name in labels or sorted(catalog['entries']):
        item=catalog['entries'][name]
        if name=='original':
            if action=='build':
                from scripts.initial import build
                build(key,['nv'])
        else:resolve(item['run'])
        root=path(key,item)
        check(root,item['hashes'])
        print(key,name,item['hashes']['packed.safetensors'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['record','verify','build'])
    p.add_argument('key',nargs='?',choices=KEYS)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--label',action='append')
    a=p.parse_args()
    if a.action=='record':record(a.preflight)
    else:
        for k in ([a.key] if a.key else KEYS):reproduce(a.action,k,a.preflight,a.label)
