"""Exercise full-size operations via the actual deployed entry points after tile selection."""
import os,struct,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from walshlm import codec as c
from walshlm.queue import atomic,read,sha,ident
from .probe import payload,api
from .adapt import FORMATS
from .tuning import MODES,main as verify
from .triton_profile import SHAPES,variants

def error(y,truth):
    diff=(y-truth).astype('d')
    rel=float(np.linalg.norm(diff)/np.linalg.norm(truth.astype('d')))
    if not rel<=.01:raise ValueError(('incorrect result',rel))
    return dict(relative_rms=rel,max_abs=float(np.abs(diff).max()))

def operation(p,implementation,mode,m,n,batch,blob,x,selected):
    idx=144+FORMATS.index(mode)
    if p is not None:
        p.stdin.write(struct.pack('<4i',idx,n,m,batch)+blob+x.tobytes())
        p.stdin.flush()
        y=np.frombuffer(p.stdout.read(4*m*batch),'<f4').reshape(batch,m)
        w=torch.tensor(np.frombuffer(blob,'u1',offset=4),device='cuda')
        g=torch.tensor(np.frombuffer(blob,'<f4',count=1),device='cuda')
        a=torch.tensor(x,device='cuda')
        out=torch.empty((batch,m),device='cuda',dtype=torch.float32)
        status=implementation(idx,int(selected),w.data_ptr(),a.data_ptr(),g.data_ptr(),out.data_ptr(),
                              n,m,batch,torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(status)
        match=out.cpu().numpy()
    else:
        from walshlm.packed import PackedLinear,_linear
        block=PackedLinear(mode,blob,(m,n),version=3).cuda()
        a=torch.tensor(x,dtype=torch.bfloat16,device='cuda')
        y=block(a).float().cpu().numpy()
        bm,bn,bg,warps=variants(batch)[selected]
        out=torch.empty((batch,m),device='cuda',dtype=torch.bfloat16)
        _linear[((batch+bm-1)//bm,(m+bn-1)//bn)](
            a,block.payload,block.steps,block.mask,block.book,out,batch,m,n,
            block.tag,block.width,bm,bn,bg,num_warps=warps)
        match=out.float().cpu().numpy()
    return y,match

@torch.inference_mode()
def run(arch):
    if arch not in ('hip','triton') or torch.cuda.device_count()!=1:raise ValueError('backend or GPU count')
    verify(True)
    rows=read(Path('results/kernel-choices.json'))[arch]['rows']
    choices={(r['mode'],r['output'],r['input'],r['batch']):r['selected'] for r in rows}
    files=['runtime/dispatch_test.py','runtime/probe.py','runtime/triton_profile.py','runtime/choices.h',
           'runtime/enable.py','runtime/tile.h','walshlm/packed.py','walshlm/tiles.py','results/kernel-choices.json']
    impl=p=None
    build={}
    if arch=='hip':
        impl,build=api()
        folder=Path(os.environ.get('LLAMA_BUILD','.local/range-hip'))/'bin'
        for f in ('walsh-linear','libggml-hip.so','libggml-base.so'):build[f]=sha(folder/f)
        p=subprocess.Popen([str(folder/'walsh-linear'),'1'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    spec=dict(code={f:sha(f) for f in files},arch=arch,seed=143225,build=build,torch=str(torch.__version__))
    cache=Path('.local/dispatch')/ident(spec)
    default='0' if p is not None else 'v2'
    results=[]
    try:
        for mode in MODES:
            for m,n in SHAPES:
                if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                path=cache/f'{mode}-{m}-{n}.json'
                if not path.exists():
                    rng=np.random.default_rng([spec['seed'],FORMATS.index(mode),m,n])
                    blob,w=payload(mode,m,n,rng)
                    records=[]
                    for batch in (1,4,128):
                        selected=choices.get((mode,m,n,batch),default)
                        x=np.ascontiguousarray(c.as_float(c.bf16(rng.standard_normal((batch,n)))),dtype='<f4')
                        y,match=operation(p,impl,mode,m,n,batch,blob,x,selected)
                        exact=np.array_equal(y,match)
                        comparison=error(y,match)
                        if not exact and (arch=='triton' or comparison['relative_rms']>1.e-5):
                            raise ValueError((mode,m,n,batch,selected,comparison))
                        records.append(dict(mode=mode,output=m,input=n,batch=batch,choice=selected,
                            matches_probe=exact,probe_error=comparison,oracle=error(y,x@w.T)))
                    atomic(path,dict(design=ident(spec),rows=records))
                data=read(path)
                if data['design']!=ident(spec) or len(data['rows'])!=3:raise ValueError('dispatch inputs')
                results.extend(data['rows'])
                print(arch,mode,m,n,len(results),flush=True)
    finally:
        if p:
            p.stdin.close()
            if p.wait()!=0:raise ValueError('linear worker failure')
    atomic(Path('results')/('dispatch-'+arch+'.json'),dict(spec=spec,rows=results))
if __name__=='__main__':run(sys.argv[1])
