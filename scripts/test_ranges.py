"""Exercise every bitmap density, all legal exponent values and tail tiles in packed GEMV and GEMM."""
import sys
import torch
import numpy as np
from pathlib import Path
from walshlm import page,wide,codec,loader
from walshlm.packed import PackedLinear
from walshlm.queue import atomic,sha

def fixture(mode):
    base,kind=mode.split('-')
    rng=np.random.default_rng(128)
    marks=np.arange(32)[None,:]<np.arange(33)[:,None]
    for row in marks:rng.shuffle(row)
    exp=rng.integers(1,17,marks.shape)*marks
    if kind=='page':ids=rng.integers(0,1<<page.WIDTH,size=marks.shape)
    else:
        ids=rng.integers(0,65536,size=marks.shape)
        hi=np.arange(256)
        ids.flat[:256]=hi*256+15-(hi%16)
    codes=rng.integers(0,{'w4':16,'pair':32,'w2':4}[base],(ids.size,16 if base=='pair' else 32))
    scale=float(np.float32(.011))
    blob=(page.pack(base,scale,ids,codes,exp) if kind=='page' else codec.serialize(base,scale,ids.flatten(),codes))
    return blob,(66,511)

@torch.inference_mode()
def run(device):
    if device=='cuda':from scripts.diagnose import _extract
    records=[]
    torch.manual_seed(1729)
    for mode in loader.RANGED:
        blob,shape=fixture(mode)
        ref=torch.from_numpy(loader.decode(mode,blob)).float().bfloat16().to(device)
        layer=PackedLinear(mode,blob,shape).to(device)
        if device=='cuda':
            buf=torch.empty_like(ref)
            _extract[(len(buf)//32,)](layer.payload,layer.steps,layer.mask,layer.book,buf,len(buf),layer.tag,layer.width)
            torch.testing.assert_close(buf,ref,rtol=0.,atol=1.e-10)
        w=ref.reshape(shape[0],-1)[:,:shape[1]]
        for m in (1,4,17):
            x=torch.randn(m,shape[1],dtype=torch.bfloat16,device=device)
            y=x.float()@w.float().T
            for v in (0,1,2):
                layer.version=v
                out=layer(x).float()
                err=float((out-y).norm()/y.norm())
                if err>=.01:raise ValueError((mode,m,v,err))
                records.append(dict(mode=mode,batch=m,version=v,error=err))
        print(device,mode,max(r['error'] for r in records[-9:]),flush=True)
    atomic(Path('results')/('range-runtime-'+device+'.json'),dict(rows=records,shape=shape,
        code={f:sha(f) for f in ('scripts/test_ranges.py','walshlm/packed.py','walshlm/loader.py',
            'walshlm/page.py','walshlm/codec.py','walshlm/wide.py','walshlm/variable.py')}))
if __name__=='__main__':run(sys.argv[1])
