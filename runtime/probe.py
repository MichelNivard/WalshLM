"""Isolated kernel correctness and HIP event profiling. Do not mix timing with training."""
from pathlib import Path
import ctypes as C,time,sys,os
import numpy as np
import torch
from walshlm import codec as c,page,loader
from walshlm.queue import atomic,ident,sha,read
from runtime.probe_build import spec,WORK
from runtime.adapt import FORMATS
from runtime.monitor import hardware,Monitor
from runtime.benchmark import summary

def api():
    home=WORK/ident(spec())
    lib=home/'libprobe.so'
    check=read(home/'receipt.json')
    if check!=dict(spec=spec(),sha256=sha(lib)):raise ValueError('rebuild the HIP probes')
    if not torch.version.hip or torch.cuda.device_count()!=1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1100'):
        raise ValueError('select one gfx1100 card')
    fn=C.CDLL(str(lib.resolve())).probe
    fn.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*4+[C.c_int]*3+[C.c_void_p]
    fn.restype=C.c_int
    return fn,check

def payload(tag,m,n,rng):
    kind=tag.removesuffix('-rope')
    base=tag.split('-')[0]
    groups=m*n//c.GROUP[base]
    bits={'nv':4,'w4':4,'pair':5,'w2':2,'d4':8,'d4x':9}[base]
    gain=.00040327 if base=='nv' else .0234891
    k=(c.BLOCK_BYTES[base]-(1 if base in ('d4x','nv') else 2))*8//bits
    q=rng.integers(1<<bits,size=(groups,k),dtype='i')
    ids=rng.integers(127 if base=='nv' else 256 if base=='d4x' else 65536,size=groups)
    if kind in page.MODES:
        hist=np.arange(groups//32)%33
        ext=(np.arange(32)[None,:]<hist[:,None])*rng.integers(1,17,(groups//32,32))
        for row in ext:rng.shuffle(row)
        ids=rng.integers(0,1<<page.WIDTH[hist])
        blob=page.pack(base,gain,ids,q,ext)
    else:blob=c.serialize(base,gain,ids,q)
    w=c.as_float(c.bf16(loader.decode(kind,blob,(m,n))))
    if kind!=tag:w=w.reshape(-1,2,32,n).swapaxes(1,2).reshape(m,n)
    return blob,w

def test(fn,tag,m,n,batches,measure=False):
    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
    card='card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1)
    rng=np.random.default_rng(86427)
    blob,w=payload(tag,m,n,rng)
    weights=torch.tensor(np.frombuffer(blob,'u1',offset=4),device='cuda')
    gain=torch.tensor(np.frombuffer(blob,'<f4',count=1),device='cuda')
    stream=torch.cuda.current_stream().cuda_stream
    code=144+FORMATS.index(tag)
    rows=[]
    for b in batches:
        inputs=c.as_float(c.bf16(rng.standard_normal((b,n))))
        target=inputs@w.T
        x=torch.tensor(inputs,device='cuda')
        out=torch.empty((b,m),device='cuda',dtype=torch.float32)
        args=(weights.data_ptr(),x.data_ptr(),gain.data_ptr(),out.data_ptr(),n,m,b,stream)
        def launch(i):
            rc=fn(code,i,*args)
            if rc:raise RuntimeError((tag,i,rc))
        variants=[0,1,2] if b<=4 else [0,3,4]
        if b==4 and not measure:variants+=[3,4]
        info={}
        for i in variants:
            out.fill_(float('nan'))
            launch(i)
            err=out.cpu().numpy().astype('d')-target
            rms=float(np.square(err).mean()**.5)
            norm=float(np.square(target.astype('d')).mean()**.5)
            ratio=rms/max(norm,1.e-10)
            if not (ratio<=.01 and rms<=.01*norm+1.e-5):raise ValueError((tag,m,n,b,i,rms,norm,ratio))
            if i>=3:tile=32 if i==3 else 64
            else:tile=1 if b==1 else 8 if i==0 else 4
            info[str(i)]=dict(error=ratio,rms=rms,max_abs=float(np.max(abs(err))),
                minimum_bytes=len(blob)+4*b*(m+n),weight_bytes_before_cache=(len(blob)-4)*((b+tile-1)//tile),
                workspace_bytes=0,local_tile_bytes=(32+tile)*34*2 if i>=3 else 0)
        if measure:
            # Warm the event objects too. Feed a sequence of kernels to amortize launch gaps.
            rounds=11
            reps=32 if b<=4 else 6
            traces={i:[] for i in variants}
            for i in variants:
                for _ in range(3):launch(i)
            torch.cuda.synchronize()
            timers=[torch.cuda.Event(enable_timing=True) for i in range(reps+1)]
            for e in timers:e.record()
            timers[-1].synchronize()
            for r in range(rounds):
                for i in rng.permutation(variants).tolist():
                    while hardware(card)['margin_mc']<16000:
                        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                        time.sleep(2)
                    timers[0].record()
                    for j in range(reps):
                        launch(i)
                        timers[j+1].record()
                    timers[-1].synchronize()
                    traces[i].append([timers[j].elapsed_time(timers[j+1]) for j in range(reps)])
            for i in variants:
                stats=summary(np.median(traces[i],axis=1))
                if not stats['median']>0:raise ValueError('invalid timer')
                info[str(i)].update(event_ms=traces[i],round_medians_ms=stats,
                    effective_minimum_GB_s=info[str(i)]['minimum_bytes']/(1.e6*stats['median']))
        rows.append(dict(mode=tag,output=m,input=n,batch=b,variants=info))
    print(tag,m,n,len(rows),'max rel',max(z['error'] for r in rows for z in r['variants'].values()),flush=True)
    return rows

def run(action):
    if action not in ('check','profile'):raise ValueError(action)
    measure=action=='profile'
    if measure:
        from runtime.measure import idle
        idle()
    fn,check=api()
    result=[]
    if not measure:
        for tag in FORMATS:
            m=128 if tag.endswith('-rope') else 96 if '-page' in tag else 77
            result+=test(fn,tag,m,576,[1,4,19,64,67])
        for tag,m,n in [('w4-wide',128,2048),('pair-page',96,8192),('w2',192,1536)]:
            result+=test(fn,tag,m,n,[1,4,127])
        atomic(Path('results/hip-tile-check.json'),dict(implementation=check,probe=sha(__file__),rows=result))
        return
    if read(Path('results/hip-tile-check.json'))['implementation']!=check:raise ValueError('revalidate kernels')
    cases=list((mode,m,n) for mode in ('nv','w4','w4-wide','w4-page','pair','pair-wide','pair-page',
        'w2','w2-wide','w2-page') for m,n in [(576,576),(192,576),(1536,576),(576,1536),(2048,2048),(8192,2048),(2048,8192)])
    np.random.default_rng(86427).shuffle(cases)
    for tag,m,n in cases:
        cfg=dict(implementation=check,probe=sha(__file__),mode=tag,m=m,n=n)
        p=WORK/(ident(cfg)+'.json')
        if not p.exists():
            with Monitor(['card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1)],os.getpid()) as monitor:
                rows=test(fn,tag,m,n,[1,4,128],True)
            atomic(p,dict(spec=cfg,device=monitor.report(),rows=rows))
        if read(p)['spec']!=cfg:raise ValueError('stale profile')
        result.append(read(p))
    atomic(Path('results/hip-tile-profile.json'),dict(profiles=result))

if __name__=='__main__':run(sys.argv[1])
