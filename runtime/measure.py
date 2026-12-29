"""Resumable, randomized timing schedules. Run after draining both devices of other study work."""
from functools import lru_cache
import fcntl,sys,os,time,subprocess,re,itertools
from pathlib import Path
import numpy as np
from walshlm.queue import atomic,ident,sha,read
from runtime.monitor import hardware
from runtime.benchmark import execute,aggregate
from runtime.latency import LENGTHS,BATCHES
from runtime.conventional import TYPES,IQ
from evaluation.freeze import KEYS,FROZEN,gate

ROOT=Path('.local/timing')
GGUF=Path('.local/gguf')
TOPOLOGIES=('single','replicas','shard')
SEED=20261229
CODE=['runtime/'+p for p in ('measure.py','monitor.py','latency.py','client.py','benchmark.py','worker.cpp',
        'enable.py','tile.h','choices.h','walsh-hip.h','walsh-cpu.h','decode.h','adapt.py','build.sh')]+[
        'walshlm/'+p for p in ('model.py','loader.py','tiles.py','packed.py','chat.py','codec.py','wide.py','page.py')]
def binary():
    return Path(os.environ.get('LLAMA_BUILD','.local/range-hip'))/'bin'

@lru_cache(None)
def checked(path,size,stamp,ino):
    result=sha(path)
    st=path.stat()
    if (size,stamp,ino)!=(st.st_size,st.st_mtime_ns,st.st_ino):raise ValueError('artifact changed')
    return result

def digest(path):
    p=Path(path)
    s=p.stat()
    return checked(p,s.st_size,s.st_mtime_ns,s.st_ino)

def implementation(runtime):
    code={p:digest(p) for p in CODE+['configs/rocm.lock','PROTOCOL.md']}
    if runtime=='ggml':
        for name in ['walsh-worker','libllama.so','libggml-base.so','libggml-hip.so','libggml-cpu.so','libggml.so']:
            code[name]=digest(binary()/name)
    return code

def wide_schedule(models,development):
    work=[(512,1,False)] if development else [(*x,False) for x in itertools.product(LENGTHS,BATCHES)]+[(32,1,True)]
    topologies=('single',) if development else TOPOLOGIES
    rng=np.random.default_rng(SEED)
    bycase=[]
    for topology in topologies:
        for length,batch,natural in work:
            for j in rng.permutation(len(models)):
                case=dict(models[j],topology=topology,length=length,batch=batch,natural=natural)
                bycase.append(case)
    return bycase

def development_models(panel):
    key=panel['key']
    if key not in KEYS:raise ValueError(key)
    out=[]
    for sid,rid in sorted(panel['release_runs'].items()):
        path=Path('.local/fitted')/key/rid
        meta=read(path/'walshlm.json')
        source=read(Path('results/dev/fitted')/key/(rid+'.json'))
        if source['split']!='development' or source['artifact']!=meta['sha256']['packed.safetensors']:
            raise ValueError('wrong source for development latency')
        out.append(dict(key=key,runtime='torch',backend='triton',version=2,model=str(path),label=sid,
            run=rid,artifact=source['artifact'],split='development',manifest=ident(panel)))
    return out

def deployed_models(key):
    if os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')!='1':
        raise ValueError('deployment runs require TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 before importing torch')
    panel=read(FROZEN)['boards'][key]
    out=[]
    used=set()
    for label in sorted(panel['methods']):
        root,entry,revision=gate(key,label)
        source=entry['kind']=='bf16'
        artifact=entry['hashes']['model.safetensors' if source else 'packed.safetensors']
        if artifact in used:continue
        used.add(artifact)
        spec=dict(key=key,label=label,manifest=revision,split='deployment',run=entry.get('run','source'))
        out.append(dict(spec,runtime='torch',backend='bf16' if source else 'triton',version=3,
                        model=str(root),artifact=artifact))
        if source:
            file=GGUF/(key+'-bf16.gguf')
            ref=read(Path('results')/('gguf-'+key+'-Q2_K.json'))['source']
        else:
            file=GGUF/'locked'/(key+'-'+artifact+'.gguf')
            ref=read(file.with_suffix('.json'))
            if not ref['round_trip'] or entry['projection_bytes']!=ref['projection_bytes']:
                raise ValueError('need round-trip verified GGUF')
        out.append(dict(spec,runtime='ggml',backend='bf16' if source else 'hip',model=str(file),
                        artifact=ref['sha256'],bin=str(binary())))
    for tag in (*TYPES,*IQ):
        d=read(Path('results')/('gguf-'+key+'-'+tag+'.json'))
        if d['spec']['key']!=key or d['spec']['type']!=tag:raise ValueError('wrong comparator')
        out.append(dict(key=key,label=tag,manifest=revision,split='deployment',runtime='ggml',backend='conventional',
                        model=str(GGUF/(key+'-'+tag+'.gguf')),artifact=d['output']['sha256'],bin=str(binary())))
    for case in out:
        case['attention']='ggml' if case['runtime']=='ggml' else 'sdpa-aotriton-enabled'
    return out

def stop():
    if Path('.local/STOP').exists():raise RuntimeError('stop requested')

def idle():
    # The display compositor and OS remain active. Require three low-load samples on both GPUs.
    from scripts.temperatures import ready
    ok=0
    history=[]
    while ok<3:
        stop()
        for card in ('card1','card2'):
            if not ready(card):raise ValueError('no sensors')
        samples=[hardware(card) for card in ('card1','card2')]
        if any(s['busy_pct'] is None for s in samples):raise ValueError('busy data unavailable')
        if all(s['margin_mc']>=16000 and s['busy_pct']<=10 and s['vram']<2.5*2**30 for s in samples):
            ok+=1
            history.append(samples)
            if ok<3:time.sleep(.4)
        else:
            ok=0
            history=[]
            time.sleep(3)
    return history

def fingerprint(case):
    model=Path(case['model'])
    file=model if case['runtime']=='ggml' else model/('model.safetensors' if case['backend']=='bf16' else 'packed.safetensors')
    if digest(file)!=case['artifact']:raise ValueError('binary changed')
    public={k:v for k,v in case.items() if k not in ('model','bin')}
    public.update(code=implementation(case['runtime']),bytes=file.stat().st_size,
        random_seed=SEED,warmups=2,repeats=7,max_new_tokens=128,kv='bf16',os_cache='uncontrolled')
    return public

def validate(record,spec):
    if record['spec']!=spec:raise ValueError('stale timing')
    workers=record['workers']
    if len(workers)!=(2 if spec['topology']=='replicas' else 1):raise ValueError('replica coverage')
    for w in workers:
        if len(w['warmup'])!=2 or len(w['measured'])!=7:raise ValueError('repetitions')
        for s in w['warmup']+w['measured']:
            if s['batch']!=spec['batch'] or len(s['step_ms'])!=s['generated']-1:raise ValueError('shape')
            if not spec['natural'] and (s['prompt']!=spec['length'] or s['generated']!=128):
                raise ValueError('workload changed')
            if not 0<s['generated']<=128 or s['seconds']<=0:raise ValueError('bad generation')
        if len(w['timed_memory']['devices'])!=(2 if spec['topology']=='shard' else 1):
            raise ValueError('memory measurement')
    if aggregate(workers)!=record['summary']:raise ValueError('incorrect timing summary')

def placement(log,spec):
    text=log.read_text()
    m=re.search(r'offloaded (\d+)/(\d+) layers to GPU',text)
    if not m or m[1]!=m[2]:raise ValueError('GGML layer fallback')
    extra={}
    for dev,kind,size in re.findall(r'(ROCm\d+|ROCm_Host|CPU_Mapped)\s+(model|KV|compute|output) buffer size =\s*([\d.]+) MiB',text):
        extra[dev+'-'+kind]=float(size)
    for i in range(1+int(spec['topology']=='shard')):
        if any('ROCm'+str(i)+'-'+k not in extra for k in ('model','KV','compute')):
            raise ValueError('missing buffer measurements')
    return dict(layers=int(m[1]),mib=extra)

def timed(case,verify=False):
    spec=fingerprint(case)
    root=ROOT/ident(spec)
    dest=root/'result.json'
    if not dest.exists() and not verify:
        history=idle()
        print('begin',root.name,spec['key'],spec['label'],spec['runtime'],spec['topology'],
              spec['length'],spec['batch'],spec['natural'],flush=True)
        record=execute(case,root)
        record.update(spec=spec,initial_device_state=history)
        if spec['runtime']=='ggml':
            record['placement']=[placement(root/f'ggml-{i}.log',spec) for i in range(len(record['workers']))]
        validate(record,spec)
        atomic(dest,record)
        atomic(root/'receipt.json',dict(sha256=sha(dest),spec=ident(spec)))
        print('verified',root.name,record['summary']['aggregate_end_to_end_tps']['median'],flush=True)
    receipt=root/'receipt.json'
    if not receipt.exists() and dest.exists() and not verify:
        validate(read(dest),spec)
        atomic(receipt,dict(sha256=sha(dest),spec=ident(spec)))
    if read(receipt)!=dict(sha256=sha(dest),spec=ident(spec)):raise ValueError('receipt mismatch')
    record=read(dest)
    validate(record,spec)
    return record

def development_latency(panel):
    out={}
    for case in wide_schedule(development_models(panel),True):
        row=timed(case,True)
        s=row['summary']
        out[case['label']]=dict(run=case['run'],artifact=case['artifact'],median_ms=s['step_ms']['median'],
            repeats=s['repeats'],timing=ident(row['spec']),decode_tps=s['decode_tps'])
    return out

def run(scope,keys,verify=False):
    if scope not in ('development','deployment'):raise ValueError('timing scope')
    if not keys or any(k not in KEYS for k in keys):raise ValueError('keys')
    models=[]
    for key in keys:
        if scope=='development':models+=development_models(read(Path('.local/panels')/(key+'.json')))
        else:models+=deployed_models(key)
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'schedule.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key in keys:
            reports=[]
            inputs={}
            subset=[m for m in models if m['key']==key]
            schedule=wide_schedule(subset,scope=='development')
            for n,case in enumerate(schedule):
                stop()
                atomic(ROOT/'active.json',dict(key=key,scope=scope,index=n,count=len(schedule),time=time.time()))
                row=timed(case,verify)
                shape=(case['length'],case['batch'],case['natural'])
                inp=row['workers'][0]['measured'][0]['input_sha256']
                if inputs.setdefault(shape,inp)!=inp:raise ValueError('prompt mismatch')
                reports.append(dict(order=n,id=ident(row['spec']),input_sha256=inp,
                    **{k:case[k] for k in ('label','runtime','backend','topology','length','batch','natural','artifact')},
                    summary=row['summary'],measurements=[r['timed_memory'] for r in row['workers']],
                    placement=row.get('placement')))
            atomic(Path('results/timing')/(scope+'-'+key+'.json'),dict(key=key,scope=scope,seed=SEED,rows=reports))
        atomic(ROOT/'active.json',dict(status='complete',scope=scope,keys=keys,time=time.time()))

if __name__=='__main__':run(sys.argv[1],[k for k in sys.argv[2:] if k!='--verify'],'--verify' in sys.argv)

