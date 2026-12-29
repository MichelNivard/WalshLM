"""Isolated launch comparison using the deployed decoder and common BF16 operands."""
from pathlib import Path
import math,sys,os,time
import torch,numpy as np
from walshlm.packed import PackedLinear,_linear
from walshlm.queue import atomic,ident,read,sha
from runtime.probe import payload
from runtime.benchmark import summary
from runtime.monitor import hardware,Monitor
from runtime.measure import idle,stop

MODES=('nv','w4','w4-wide','w4-page','pair','pair-wide','pair-page','w2','w2-wide','w2-page')
SHAPES=((576,576),(192,576),(1536,576),(576,1536),(2048,2048),(8192,2048),(2048,8192))
SEED=86427
def variants(batch):
    # Rows of activations, outputs, groups per row and warps. v1 and v2 share a prefill path.
    if batch==1:return dict(v0=(1,16,1,4),v1=(1,4,16,4),v2=(16,16,4,4),
                            short=(1,4,4,1),pair=(1,2,16,2))
    return dict(v0=(16,16,1,4),v2=(16,16,4,4),tile32=(32,16,2,4),tile64=(64,16,2,4))

def event_series(callback,card,rng,rounds,count):
    events=[torch.cuda.Event(enable_timing=True) for _ in range(count+1)]
    for e in events:e.record()
    events[-1].synchronize()
    records={k:[] for k in callback}
    for _ in range(rounds):
        for key in rng.permutation(list(callback)):
            stop()
            while hardware(card)['margin_mc']<16000:
                stop()
                time.sleep(2)
            fn=callback[key]
            events[0].record()
            for e in events[1:]:
                fn()
                e.record()
            events[-1].synchronize()
            records[key].append([a.elapsed_time(b) for a,b in zip(events,events[1:])])
    return records

@torch.inference_mode()
def measure(tag,n,k,batches,card,timing):
    rng=np.random.default_rng(SEED)
    blob,w=payload(tag,n,k,rng)
    layer=PackedLinear(tag,blob,(n,k),2).cuda()
    ref=torch.tensor(w,device='cuda',dtype=torch.bfloat16)
    rows=[]
    for b in batches:
        x=torch.tensor(rng.standard_normal((b,k)),device='cuda',dtype=torch.bfloat16)
        out=torch.empty((b,n),device='cuda',dtype=torch.bfloat16)
        expected=x.float()@ref.float().T
        norm=float(expected.square().mean().sqrt())
        tests=variants(b)
        options={}
        functions={}
        def evaluate(shape):
            bm,bn,bg,warps=shape
            def launch():
                return _linear[((b+bm-1)//bm,(n+bn-1)//bn)](
                    x,layer.payload,layer.steps,layer.mask,layer.book,out,b,n,k,
                    layer.tag,layer.width,bm,bn,bg,num_warps=warps)
            return launch
        for key,shape in tests.items():
            fn=evaluate(shape)
            functions[key]=fn
            out.fill_(float('nan'))
            compiled=fn()
            if key in ['v0','v1','v2']:
                layer.version=int(key[-1])
                if not torch.equal(out,layer(x)):raise ValueError(('version drift',key,tag,n,k,b))
            err=(expected-out.float()).abs()
            rms=float(err.square().mean().sqrt())
            rel=rms/norm
            if not (rel<=.01 and rms<=.01*norm+1.e-5):raise ValueError(('error',tag,n,k,b,key,rel))
            options[key]=dict(shape=list(shape),rms=rms,error=rel,max_abs=float(err.max()),
                scratch_bytes=getattr(compiled.metadata,'global_scratch_size',None),
                shared_bytes=getattr(compiled.metadata,'shared',None),registers=getattr(compiled,'n_regs',None),
                spills=getattr(compiled,'n_spills',None),weight_bytes_before_cache=(len(blob)-4)*math.ceil(b/shape[0]),
                minimum_bytes=len(blob)+2*b*(k+n))
        if timing:
            for fn in functions.values():
                for _ in range(3):fn()
            torch.cuda.synchronize()
            traces=event_series(functions,card,rng,11,24 if b<=4 else 6)
            for key,trace in traces.items():
                m=summary(np.median(trace,axis=1))
                if m['median']<=0:raise ValueError('bad timer')
                options[key].update(event_ms=trace,round_medians_ms=m,
                    effective_minimum_GB_s=options[key]['minimum_bytes']/(1.e6*m['median']))
        rows.append(dict(mode=tag,output=n,input=k,batch=b,variants=options))
    print(tag,n,k,'largest relative error',max(v['error'] for r in rows for v in r['variants'].values()),flush=True)
    return rows

def run(action):
    if action not in ('profile','check'):raise ValueError('action')
    card='card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1)
    if action=='profile':idle()
    if torch.cuda.device_count()!=1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1100'):
        raise ValueError('single gfx1100 card')
    pin=dict(code={p:sha(p) for p in ['runtime/triton_profile.py','runtime/probe.py','walshlm/packed.py',
        'walshlm/loader.py','runtime/monitor.py','configs/rocm.lock']},gpu=card,seed=SEED,torch=str(torch.__version__))
    cases=[(tag,n,k) for tag in MODES for n,k in (SHAPES if action=='profile' else [(192,576)])]
    np.random.default_rng(SEED).shuffle(cases)
    result=[]
    for tag,n,k in cases:
        stop()
        spec=dict(**pin,mode=tag,n=n,k=k,action=action)
        path=Path('.local/triton-profiles')/(ident(spec)+'.json')
        if not path.exists():
            with Monitor([card],os.getpid()) as monitor:
                rows=measure(tag,n,k,[1,4,128],card,action=='profile')
            atomic(path,dict(spec=spec,device=monitor.report(),rows=rows))
        if read(path)['spec']!=spec:raise ValueError('changed profile')
        result.append(read(path))
    atomic(Path('results')/('triton-tiles-'+action+'.json'),dict(profiles=result))

if __name__=='__main__':run(sys.argv[1])
