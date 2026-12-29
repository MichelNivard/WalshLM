"""Reciprocal development interventions. Diagnostic only, never a deployable artifact."""
from pathlib import Path
import sys,time,gc,struct
import torch
import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer
from scripts.offload_score import Teacher
from scripts.range_report import contrasts
from walshlm import dev,wide,codec,loader
from walshlm.data import development
from walshlm.queue import atomic,ident,read,sha
from walshlm.metrics import summarize

def sources(key):
    if key not in ('SmolLM2-1.7B','SmolLM2-1.7B-Instruct'):raise ValueError('large only')
    grid=Path('.local/grid')/key
    old,new=[read(grid/k/(k+'-000.json'))['id'] for k in ('pilot','wide')]
    roots=[Path('.local/fitted')/key/r for r in (old,new)]
    meta=[read(p/'walshlm.json') for p in roots]
    if [m['mode'] for m in meta]!=['w4','w4-wide'] or meta[0]['projections']!=meta[1]['projections']:
        raise ValueError('treatments')
    for p,m in zip(roots,meta):
        if sha(p/'packed.safetensors')!=m['sha256']['packed.safetensors']:raise ValueError('artifact')
    return roots,meta

def swaps(key):
    paths,meta=sources(key)
    files=[str(p/'packed.safetensors') for p in paths]
    stats=[]
    replace={}
    with safe_open(files[0],framework='pt',device='cpu') as a,safe_open(files[1],framework='pt',device='cpu') as b:
        for name in sorted(meta[0]['projections']):
            original,new=a.get_tensor(name).numpy(),b.get_tensor(name).numpy()
            v,w=[x[4:].reshape(-1,18) for x in (original,new)]
            ids=w[:,0].astype('i')+256*w[:,1].astype('i')
            slots=wide.slots(ids)
            ext=slots>15
            pos=np.flatnonzero(ext)
            different=np.any(v!=w,1)
            changed_scale=bool((original[:4]!=new[:4]).any())
            stats.append(dict(projection=name,groups=len(v),gain_changed=changed_scale,
                ordinary_selectors_or_codes_changed=int((~ext&different).sum()),extended=len(pos),
                extended_payload_changed=int((ext&different).sum()),exponents=np.bincount(slots[pos]-16,minlength=12).tolist()))
            if len(pos):
                # A single-row BLAS matvec changes the order of near-zero cancellation.
                # Use the same full matrix dimensions as the stored model loader.
                before=codec.decode('w4',original.tobytes())[pos]
                after=wide.decode('w4',new[:4].tobytes()+w[pos].tobytes())
                replace[name]=(torch.tensor(pos),torch.tensor(before,dtype=torch.float).bfloat16(),
                               torch.tensor(after,dtype=torch.float).bfloat16())
    expected=read(Path('results')/('range-quality-'+key+'.json'))
    n=sum(r['extended'] for r in stats)
    if n!=next(r['ranges']['extended'] for r in expected['rows'] if r['method']=='w4-wide'):
        raise ValueError('unregistered intervention')
    manifest=dict(key=key,models=[p.name for p in paths],code=sha(__file__),groups=sum(r['groups'] for r in stats),
        extended=n,gain_changes=sum(r['gain_changed'] for r in stats),
        ordinary_changes=sum(r['ordinary_selectors_or_codes_changed'] for r in stats),per_matrix=stats)
    atomic(Path('results')/('intervention-census-'+key+'.json'),manifest)
    print(key,n,manifest['ordinary_changes'],manifest['gain_changes'],flush=True)
    return paths,manifest,replace

@torch.inference_mode()
def measure(key):
    paths,manifest,changes=swaps(key)
    src=Path('.local/models')/key
    chat=key.endswith('Instruct')
    records=development(key)
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    refs={}
    for name,file in [('bf16','bf16'),('original','nv')]:
        refs[name]=read(Path('results/dev/initial')/key/(file+'.json'))
    anchor=read(Path('.local/grid')/key/'anchor'/'anchor-001.json')['id']
    for name,rid in zip(('matched','pilot','wide'),(anchor,*manifest['models'])):
        refs[name]=read(Path('results/dev/fitted')/key/(rid+'.json'))
    teacher=None
    for i,base in enumerate(paths):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        label=('inject','restore')[i]
        dest=Path('results')/('intervention-'+key+'-'+label+'.json')
        if dest.exists():
            if read(dest)['census']!=ident(manifest):raise ValueError('changed experiment')
            continue
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        if teacher is None:teacher=Teacher(src,records,'cuda')
        teacher.index=0
        engine=loader.load(base,'decoded','cpu')
        for name,pair in changes.items():
            pos=pair[0]
            target=engine.get_parameter(name).view(-1,32)
            if not torch.equal(target[pos],pair[i+1]):raise ValueError('wrong source reconstruction '+name)
            target[pos]=pair[2-i]
        engine.to('cuda')
        items=dev.measure(engine,teacher,records,chat,'cuda')
        if teacher.index!=len(teacher.states):raise ValueError('coverage')
        total=summarize([r['stats'] for r in items])
        gen=dev.generated(engine,tok,'cuda') if chat else []
        scores={g:float(np.mean([r['success'] for r in gen if r['family']==g])) for g in sorted({r['family'] for r in gen})}
        rank=float(np.mean(list(scores.values()))) if chat else float(np.mean([
            summarize([r['stats'] for r in items if r['source']==s])['nll'] for s in sorted({r['source'] for r in items})]))
        d=dict(key=key,split='development',intervention=label,base=base.name,census=ident(manifest),
               items=items,total=total,generation=gen,generated_scores=scores,primary=rank,
               peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
        d['comparisons']={k:dict(reference=x['total'],generated=x['generated_scores'],run=x['method'],
               contrasts=contrasts(d,x)) for k,x in refs.items()}
        atomic(dest,d)
        print(key,label,rank,total,flush=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    if sys.argv[1] not in ('census','measure'):raise SystemExit('census or measure')
    for key in sys.argv[2:]:(swaps if sys.argv[1]=='census' else measure)(key)
