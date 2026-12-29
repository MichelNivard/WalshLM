import os,sys,json,time
from pathlib import Path
import numpy as np, torch
from walshlm import codec as c
from walshlm.packed import PackedLinear

@torch.inference_mode()
def main():
    report=[]
    g=np.random.default_rng(42)
    torch.manual_seed(1729)
    for mode in sys.argv[1:] or c.BLOCK_BYTES:
        for n,k in [(19,33),(576,576),(192,576),(576,1536),(1536,576),(2048,2048),(8192,2048),(2048,8192)]:
            if mode.startswith('d4') and n*k>2**20: continue
            w=g.normal(size=(n,k)).astype('f')/np.sqrt(k)
            w[0]=0
            w[1,0]=4.
            groups=n*((k+31)//32)
            ids=g.integers(0,256 if mode=='d4x' else 65536,groups) if mode!='nv' else None
            b=c.encode(mode,w,ids)
            ref=torch.from_numpy(c.decode(mode,b,(n,k))).bfloat16().cuda()
            layer=PackedLinear(mode,b,(n,k)).cuda()
            for m in (1,17):
                x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
                y=x.float()@ref.float().T
                for v in (0,1):
                    layer.version=v
                    out=layer(x).float()
                    error=(out-y).norm()/y.norm()
                    assert error<.01,(mode,m,n,k,v,error.item())
                    if n==19: continue
                    a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    for _ in range(3): layer(x)
                    a.record()
                    for _ in range(10): layer(x)
                    z.record()
                    z.synchronize()
                    report.append(dict(mode=mode,in_features=k,out_features=n,batch=m,version=v,
                                       relative_error=error.item(),microseconds=a.elapsed_time(z)*100))
            print(mode,n,k,'ok',flush=True)
            Path(os.environ.get('TRACE','.local/packed-test.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
