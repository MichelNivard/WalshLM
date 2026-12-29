"""Instrument the HIP input loads separately. Source-level operands are not physical DRAM transactions."""
import ctypes as C
import sys,os,subprocess,re,time
from pathlib import Path
import numpy as np
from walshlm.queue import atomic,read,sha,ident
from runtime.probe_build import spec,WORK,SRC,TREE
from runtime.adapt import FORMATS
from runtime.monitor import hardware

def pin():
    cfg=spec()
    cfg.update(instrumentation=sha(__file__),header_access=sha(SRC/'access.h'))
    return cfg

def replace(s):
    s=s.replace('const unsigned char *','const wl_observed<unsigned char> *')
    return re.sub(r'const float \* (\s*__restrict__ )?x\b',r'const wl_observed<float> * \1x',s)

def build():
    orig=WORK/ident(spec())
    d=WORK/ident(pin())
    d.mkdir(exist_ok=True,parents=True)
    for name in ['wave.h','probe.hip','tile.h']:
        src=(SRC if name=='tile.h' else orig)/name
        content=replace(src.read_text())
        if name=='probe.hip':content=content.replace('#include "wave.h"','#include "access.h"\n#include "wave.h"')
        if 'const wl_observed<float> *' not in content:raise ValueError(('missing input instrumentation',name))
        (d/name).write_text(content)
    sdk=Path(os.environ['ROCM_PATH'])
    lib=d/'access.so'
    gcc=Path(subprocess.check_output(['g++','-print-file-name=libstdc++.so'],text=True).strip()).parent
    subprocess.run([sdk/'llvm/bin/clang++','-O3','-std=c++17','-shared','-fPIC','--offload-arch=gfx1100',
        '--gcc-install-dir='+str(gcc),'--rocm-path='+str(sdk),'-I'+str(SRC),'-I'+str(TREE/'ggml/include'),'-L'+str(sdk/'lib'),'-lamdhip64',
        str(d/'probe.hip'),'-o',str(lib)],check=True)
    atomic(d/'access.json',dict(spec=pin(),sha256=sha(lib)))

def summary(counts,unit):
    a=counts.cpu().numpy()
    if a.min()<0:raise ValueError('overflow')
    visits,n=np.unique(a,return_counts=True)
    return dict(unique_bytes=int((a>0).sum())*unit,requested_bytes=int(a.sum())*unit,
        histogram=[[int(i),int(j)] for i,j in zip(visits,n)],unit=unit,allocated_bytes=len(a)*unit)

def trace():
    from runtime.probe import api,payload
    import torch
    parent,check=api()
    d=WORK/ident(pin())
    lib=d/'access.so'
    receipt=read(d/'access.json')
    if receipt!=dict(spec=pin(),sha256=sha(lib)):raise ValueError('recompile access probes')
    dll=C.CDLL(str(lib.resolve()))
    init=dll.bind_access
    init.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t]*2+[C.c_void_p]
    init.restype=C.c_int
    fn=dll.probe
    fn.argtypes=parent.argtypes
    fn.restype=C.c_int
    card='card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1)
    stream=torch.cuda.current_stream().cuda_stream
    records=[]
    rng=np.random.default_rng(86427)
    for mode in FORMATS:
        m,k=(128 if mode.endswith('-rope') else 96),2048
        blob,_=payload(mode,m,k,rng)
        w=torch.tensor(np.frombuffer(blob,'u1',offset=4),device='cuda')
        g=torch.tensor(np.frombuffer(blob,'<f4',count=1),device='cuda')
        for b in [1,4,128]:
            x=torch.tensor(rng.normal(size=(b,k)),device='cuda',dtype=torch.float32)
            for variant in ([0,1,2] if b<=4 else [0,3,4]):
                if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                while hardware(card)['margin_mc']<12000:
                    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                    time.sleep(2)
                y=torch.full((b,m),float('nan'),device='cuda')
                z=torch.full_like(y,float('nan'))
                def call(kernel,out):
                    if kernel(144+FORMATS.index(mode),variant,w.data_ptr(),x.data_ptr(),g.data_ptr(),
                            out.data_ptr(),k,m,b,stream):raise RuntimeError('launch')
                call(parent,y)
                p=torch.zeros(w.numel(),device='cuda',dtype=torch.int32)
                q=torch.zeros(x.numel(),device='cuda',dtype=torch.int32)
                if init(w.data_ptr(),p.data_ptr(),w.numel(),x.data_ptr(),q.data_ptr(),x.numel(),stream):
                    raise RuntimeError('instrumentation init')
                call(fn,z)
                diff=(y-z).abs()
                if not torch.isfinite(y).all() or not torch.equal(y,z):raise ValueError((mode,variant,float(diff.max())))
                weights,inputs=summary(p,1),summary(q,4)
                if inputs['unique_bytes']!=x.numel()*4 or weights['unique_bytes']!=len(blob)-4:
                    raise ValueError(('unused data',mode,weights,inputs))
                expected=b*k*(m if variant<=2 else (m+31)//32)*4
                if inputs['requested_bytes']!=expected:raise ValueError('input read count')
                records.append(dict(mode=mode,variant=variant,output=m,input=k,batch=b,packed=weights,
                    activations=inputs,output_bytes=b*m*4,exact_output=True))
        print(mode,len(records),flush=True)
    atomic(Path('results/hip-source-traffic.json'),dict(code=receipt,reference=check,device=card,rows=records,
        scope='Per-lane operand reads before compiler elimination, broadcast or caching. Excludes the global gain, shared constants and counter stores. No timing data.'))
if __name__=='__main__':{'build':build,'trace':trace}[sys.argv[1]]()
