"""Trace flags by comparing GGUF bytes, reconstructed weights and distinct forward precisions."""
import sys,ctypes,subprocess,tempfile,shutil
import torch,numpy as np
from pathlib import Path
from walshlm.queue import atomic,read,sha
from walshlm.loader import load
from walshlm.codec import bf16,as_float
from walshlm.data import development
from runtime.adapt import tables,FORMATS,name
from runtime.export import order
from runtime.qualification import files
from runtime.client import Worker
from runtime.check import compare

def library(work,tree):
    # Reuse the actual per-group CPU implementation. Extract only its weight values.
    text=Path('runtime/walsh-cpu.h').read_text()
    block=text[text.index('struct wl_group data ='):text.index('for (int64_t b = 0; b < batch; ++b) {',text.index('int z[32]'))]
    block=block.replace('(const unsigned char *)a->data','a')
    src=work/'trace.cpp'
    src.write_text('''#include "ggml.h"
#define WL_FN static inline
#define WALSH_DATA static const
#define GGML_BF16_TO_FP32(x) (x)
#define GGML_FP32_TO_BF16(x) (x)
'''+tables()+Path('runtime/decode.h').read_text()+'''
extern "C" void unpack(int format,int m,int n,int stride,float gain,const unsigned char * a,float * output) {
    const int mode=wl_base(format);
    for (int row=0; row<m; ++row) {
        for (int col=0;col<n;col+=32) {
            const size_t index=((size_t)wl_storage_row(format,row)*n+col)/32;
'''+block+'''
            for(int i=0;i<32;++i) output[row*n+col+i]=w[i];
        }
    }
}
''')
    lib=work/'trace.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-o',str(lib),str(src),
                    '-I'+str(tree/'ggml/include')],check=True)
    fn=ctypes.CDLL(str(lib)).unpack
    fn.restype=None
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p,ctypes.c_void_p]
    return fn

def check(trace,tree,ggpath,source,model,dense):
    sys.path.insert(0,str(tree/'gguf-py'))
    import gguf
    r=gguf.GGUFReader(ggpath)
    g=gguf.GGUFReader(dense,mode='r+')
    names=gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA,model.config.num_hidden_layers)
    raw={x.name:x for x in r.tensors}
    targets={x.name:x for x in g.tensors}
    count=bad=small=0
    maximum=0.
    meta=read(source/'walshlm.json')
    for key in meta['projections']:
        layer=names.get_name(key,try_suffixes=('.weight',))
        t=raw[layer]
        typ=int(t.tensor_type)
        if typ not in range(144,144+len(FORMATS)):raise ValueError('type')
        x=model.get_parameter(key).view(torch.uint16).numpy()
        m,n=x.shape
        y=x[order(x.shape,key,model.config.to_dict())]
        z=np.empty((m,n),'f')
        gain=float(raw[layer.removesuffix('weight')+'scale'].data.ravel()[0])
        stride=int(t.n_bytes*32//(m*n))
        if stride*(m*n//32)!=t.n_bytes or not t.data.flags.c_contiguous:raise ValueError('matrix')
        trace(typ,m,n,stride,gain,t.data.ctypes.data,z.ctypes.data)
        b=bf16(z)
        diff=np.abs(as_float(b)-as_float(y))
        maximum=max(maximum,float(diff.max()))
        count+=int(z.size)
        bad+=int(np.sum(diff>=1.e-10))
        small+=int(np.sum((diff>0)&(diff<1.e-10)))
        target=targets[layer]
        if target.tensor_type!=gguf.GGMLQuantizationType.BF16 or y.nbytes!=target.n_bytes:raise ValueError('template')
        target.data.view('<u2').reshape(y.shape)[:]=y
    g.data.flush()
    if count!=meta['projection_count']:raise ValueError('coverage')
    return dict(count=count,above_tolerance=bad,near_zero=small,maximum=maximum)

def flips(a,b):
    v=b.topk(2).values
    ids=torch.nonzero(a.argmax(-1)!=b.argmax(-1)).flatten().tolist()
    return [dict(offset=i,teacher_margin=float(v[i,0]-v[i,1]),
                 reversal=float(a[i].max()-a[i,b[i].argmax()])) for i in ids]

@torch.inference_mode()
def diagnose(key,tag):
    torch.set_num_threads(2)
    if '135M' not in key:raise ValueError('small-model diagnostic')
    tree=Path('.local/src/llama-range')
    file,packed=files(key,tag)
    probe=read(Path('results/qualification')/f'cpu-{key}-{tag}.json')
    index=probe['config']['dev_index']
    ids=development(key)[index][1][:96,0]
    model=load(packed,'decoded','cpu')
    def logits(engine):
        return engine(input_ids=torch.tensor(ids,dtype=torch.long)[None,:],use_cache=False).logits[0].float()
    with tempfile.TemporaryDirectory(dir='.local') as tmp:
        work=Path(tmp)
        dense=work/'dense.gguf'
        shutil.copyfile(Path('.local/gguf')/(key+'-bf16.gguf'),dense)
        weight=check(library(work,tree),tree,file,packed,model,dense)
        print(key,tag,weight,flush=True)
        if weight['above_tolerance']:raise ValueError('weight discrepancy')
        cases={'bf16':logits(model),'fp32':logits(model.float())}
        for label,p in [('native',dense),('packed',file)]:
            with Worker('.local/range-cpu/bin',p,work/(label+'.log'),ngl=0,ctx=512,threads=2,seqs=4,verify=True) as w:
                cases[label]=torch.tensor(w.run(ids,True,1)[0])
    rows={}
    for i,j in [('packed','bf16'),('native','bf16'),('fp32','bf16'),('packed','fp32'),('packed','native')]:
        diff=compare(cases[i],cases[j])
        diff['flips']=flips(cases[i],cases[j])
        rows[i+'-vs-'+j]=diff
        print(i,j,round(diff['relative_rms'],6),diff['top1_changes'],diff['margin_over_half'],flush=True)
    atomic(Path('results')/f'drift-{key}-{tag}.json',dict(key=key,mode=tag,dev_index=index,gguf=sha(file),
        diagnostic_only=True,weights=weight,comparisons=rows,code=sha(__file__)))
if __name__=='__main__':diagnose(*sys.argv[1:])
