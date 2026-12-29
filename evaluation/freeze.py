"""Bind all four leaderboards to exact deployable artifacts before any locked score."""
from pathlib import Path
import subprocess,json,sys
from walshlm.queue import atomic,read,sha,ident,Run

KEYS=tuple(f'SmolLM2-{size}{suffix}' for size in ('135M','1.7B') for suffix in ('','-Instruct'))
RATES=('4.5','3','2.5')
FROZEN=Path('configs/locked.json')
POLICY=['PROTOCOL.md','configs/inputs.json','configs/judge.json','configs/chat-eval.json',
        'results/superseded.json','results/extra-clean.json','results/prompt-check.json','results/task-preflight.json']
def same(key,files):
    for p,digest in files.items():
        if sha(p)!=digest:raise ValueError((key,p,'changed digest'))

def path(key,entry):
    if entry['kind']=='bf16':return Path('.local/models')/key
    if entry['kind']=='original':return Path('.local/initial')/key/'nv'
    return Path('.local/fitted')/key/entry['run']

def treatment(cfg):
    # The number of Walsh selectors is independent of the fixed 126 legal NVFP4 scale choices.
    fields=dict(A=1,B=1,mix=0.,seed=1729,weighting='uniform',passes=1,metric='full',
                prose=False,emphasis=False,damp=0.,shrink=0.,direction='nearest',variant='default',
                radial=False,nonlinear=False,window=None,kl=None,sweep=None)
    return {f:cfg.get(f,x) for f,x in fields.items()}

def source(key):
    manifest=read(Path('results')/('source-'+key+'.json'))
    root=Path('.local/models')/key
    hashes={p.name:sha(p) for p in root.iterdir() if p.suffix in ('.json','.txt','.safetensors','.jinja') and
              p.name not in ('eval_results.json','all_results.json','train_results.json','trainer_state.json')}
    if hashes['model.safetensors']!=manifest['sha256']['model.safetensors']:raise ValueError('bad source')
    pins=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]
    if manifest['revision']!=pins['sha']:raise ValueError('source revision')
    for f,h in hashes.items():
        if f not in pins['files']:raise ValueError('unpinned file '+f)
        n,sig=pins['files'][f]
        if (root/f).stat().st_size!=n:raise ValueError('source size')
        if len(sig)==40:
            import hashlib
            if hashlib.sha1(f'blob {n}\0'.encode()+(root/f).read_bytes()).hexdigest()!=sig:raise ValueError(f)
        elif h!=sig:raise ValueError(f)
    return dict(kind='bf16',revision=manifest['revision'],hashes=hashes,projection_bytes=manifest['weights']*2)

def packed(key,rid=None):
    entry=dict(kind='original') if rid is None else dict(kind='fit',run=rid)
    if rid and (len(rid)!=64 or any(c not in 'abcdef0123456789' for c in rid)):raise ValueError('run identifier')
    folder=path(key,entry)
    manifest=read(folder/'walshlm.json')
    if manifest['projection_count']!=read(Path('results')/('source-'+key+'.json'))['weights']:raise ValueError('coverage')
    if rid:
        r=Run(Path('.local/runs')/rid)
        if rid in read(Path('results/superseded.json')):raise ValueError('superseded')
        if r.cfg['seed']!=1729 or r.cfg['key']!=key or manifest['provenance']['run']!=rid:raise ValueError('selection')
        r.verify(True)
        dev=read(Path('results/dev/fitted')/key/(rid+'.json'))
        if dev['artifact']!=manifest['sha256']['packed.safetensors']:raise ValueError('dev artifact')
        if read(r.path/'complete.json')['result']['file_sha']!=dev['artifact']:raise ValueError('training artifact')
        if manifest['mode']!=r.cfg['mode']:raise ValueError('inconsistent mode')
        entry.update(treatment=treatment(r.cfg),seed=r.cfg['seed'],keep=126 if r.cfg['mode']=='nv' else r.cfg['keep'])
    elif manifest['mode']!='nv' or manifest['sha256']['packed.safetensors']!=read(Path('results/dev/initial')/key/'nv.json')['artifact']:
        raise ValueError('original NVFP4')
    hashes=dict(manifest['sha256'],**{'walshlm.json':sha(folder/'walshlm.json')})
    for f,h in hashes.items():
        if Path(f).name!=f or sha(folder/f)!=h:raise ValueError('bad file')
    entry.update(hashes=hashes,mode=manifest['mode'],projection_bytes=manifest['projection_bytes'])
    return entry

def freeze(key):
    from scripts.candidates import signature,rate as rate_of
    if key not in KEYS:raise ValueError('checkpoint')
    decision=Path('results/choices')/(key+'.json')
    d=read(decision)
    seeds=[1729,3253,5051] if '135M' in key else [1729,3253]
    if d['seeds']!=seeds or d['release_seed']!=1729 or d['checkpoint']!=key:raise ValueError('seed policy')
    if d['split']!='development' or d['policy']!=sha('PROTOCOL.md'):raise ValueError('selection policy')
    registry=read(Path('results/registry.json'))
    entries={'bf16':source(key),'original':packed(key)}
    spec=read(Path('results')/('source-'+key+'.json'))
    limits=dict(zip(RATES,spec['budget_bytes'],strict=True))
    for label,rec in sorted(d['methods'].items()):
        if not label.replace('.','').replace('-','').replace('_','').isalnum() or label in entries:raise ValueError('label')
        ids=rec['runs']
        if set(ids)!=set(map(str,seeds)):raise ValueError('stability evidence')
        entry=packed(key,ids['1729'])
        sig=rec['signature']
        if ident(sig)!=rec['signature_id'] or entry['projection_bytes']!=rec['projection_bytes']:
            raise ValueError('decision mismatch')
        if entry['mode']=='nv' and entry['projection_bytes']!=limits['4.5']:raise ValueError('NVFP4 size')
        if entry['mode']!='nv':
            r=label.removeprefix('nll-')
            if r not in RATES or rate_of(sig)!=r or entry['projection_bytes']>limits[r]:raise ValueError('rate')
            if label in RATES:
                choice=d['selection'][r]
                if key.endswith('Instruct'):
                    if sig['prose']:raise ValueError('missing chat calibration')
                    choice=choice['dialogue']
                if choice['selected']!=rec['signature_id']:raise ValueError('changed winner')
        for seed in seeds:
            rid=ids[str(seed)]
            if rid in read(Path('results/superseded.json')):raise ValueError('superseded')
            ref=registry[rid]
            if ref['superseded'] or signature(ref['config'])!=sig:raise ValueError('replicate signature')
            trial=d['replicates'][rec['signature_id']]['trials'][str(seed)]
            report=Path('results/dev/fitted')/key/(rid+'.json')
            if (trial['run']!=rid or trial['artifact']!=ref['artifact_sha256'] or sha(report)!=ref['eval_sha256']
                or trial['total']!=read(report)['total']):raise ValueError('stability evidence mismatch')
            if (ref['config']['key']!=key or ref['config']['seed']!=seed or ref['config']['mode']!=entry['mode']
                or treatment(ref['config'])!=dict(entry['treatment'],seed=seed)):raise ValueError('stability configuration')
        entries[label]=entry
    for rate in RATES:
        chosen=entries[rate]
        control=entries[d['methods'][rate]['match']]
        if chosen['projection_bytes']>limits[rate] or chosen['mode']=='nv':raise ValueError('rate budget or label')
        if control['mode']!='nv' or control['treatment']!=chosen['treatment']:raise ValueError('unmatched control')
    for label in ('matched','strongest'):
        if entries[label]['mode']!='nv':raise ValueError('missing comparator')
    if d['methods']['strongest']['signature_id']!=d['selection']['nv']['selected']:raise ValueError('strongest')
    for label,rec in d['methods'].items():
        if entries[label]['mode']=='nv':continue
        ctrl=entries[rec['match']]
        if ctrl['mode']!='nv' or ctrl['treatment']!=entries[label]['treatment']:raise ValueError('unmatched fit')
    splits=sorted((Path('.local/splits')/key).glob('test-*.json'))
    if len(splits)!=2:raise ValueError('incomplete locked splits')
    return dict(decision=sha(decision),methods=entries,
        splits={f.stem:dict(index=sha(f),tokens=sha(f.with_suffix('.npy'))) for f in splits})

def create():
    if FROZEN.exists():raise FileExistsError('preserve the previous version')
    if read(Path('results/extra-clean.json'))['matches']:raise ValueError('overlap')
    record=dict(boards={key:freeze(key) for key in KEYS},policy={f:sha(f) for f in POLICY},release_seed=1729)
    atomic(FROZEN,record)
    print(ident(record),'commit the signed-off decisions and frozen manifest before evaluation')

def committed(p):
    data=subprocess.check_output(['git','show','HEAD:'+str(p)])
    if p.read_bytes()!=data:raise ValueError('uncommitted evaluation input '+str(p))

def gate(key,label):
    committed(FROZEN)
    d=read(FROZEN)
    if set(d['boards'])!=set(KEYS) or d['release_seed']!=1729:raise ValueError('incomplete selection')
    same(key,d['policy'])
    for k,b in d['boards'].items():
        decision=Path('results/choices')/(k+'.json')
        committed(decision)
        if sha(decision)!=b['decision']:raise ValueError('decision changed')
    board=d['boards'][key]
    for name,pins in board['splits'].items():
        root=Path('.local/splits')/key
        if sha(root/(name+'.json'))!=pins['index'] or sha(root/(name+'.npy'))!=pins['tokens']:raise ValueError('split changed')
    entry=board['methods'][label]
    root=path(key,entry)
    for f,h in entry['hashes'].items():
        if Path(f).name!=f or sha(root/f)!=h:raise ValueError((key,label,f))
    return root,entry,ident(d)

if __name__=='__main__':create()

