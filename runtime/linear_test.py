"""Recover decoded weights with identity inputs, then check BF16 × BF16 with FP32 sums."""
from pathlib import Path
import numpy as np
import struct,sys,subprocess,os
from walshlm import codec as c,page,loader
from walshlm.queue import atomic
from .adapt import FORMATS

def test(arch):
    rng=np.random.default_rng(86427)
    exe=Path(os.getenv('LLAMA_BUILD','.local/build-'+arch))/'bin/walsh-linear'
    p=subprocess.Popen([str(exe),str(int(arch=='hip'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    rows=[]
    for mode in FORMATS:
        tag=mode.removesuffix('-rope')
        base=mode.split('-')[0]
        for dim,m,batch in [(32,65536,32),(576,129,1),(1536,64,13),(2048,96,4),(8192,63,31)]:
            if mode.endswith('-rope'):m=((m+63)//64)*64
            if tag in page.MODES and m*dim%1024:m=((m+31)//32)*32
            n=m*dim//c.GROUP[base]
            bits={'nv':4,'w2':2,'w4':4,'pair':5,'d4':8,'d4x':9}[base]
            ids=np.arange(n)%(127 if mode=='nv' else 256 if mode=='d4x' else 65536)
            rng.shuffle(ids)
            q=rng.integers(1<<bits,size=(n,(c.BLOCK_BYTES[base]-(1 if mode in ('nv','d4x') else 2))*8//bits))
            q[:2]=np.array([0,(1<<bits)-1])[:,None]
            scale=float(np.float32(.00040327 if mode=='nv' else .0234891))
            if tag in page.MODES:
                pops=np.arange(n//32)%33
                ex=(np.arange(32)[None,:]<pops[:,None])*rng.integers(1,17,(n//32,32))
                for row in ex:rng.shuffle(row)
                ids=rng.integers(0,1<<page.WIDTH[pops])
                blob=page.pack(base,scale,ids,q,ex)
            else:blob=c.serialize(base,scale,ids,q)
            w=c.as_float(c.bf16(loader.decode(tag,blob,(m,dim))))
            if mode.endswith('-rope'):w=w.reshape(-1,2,32,dim).swapaxes(1,2).reshape(m,dim)
            if dim==32:x=np.eye(32,dtype='f')
            else:x=c.as_float(c.bf16(rng.standard_normal((batch,dim))))
            p.stdin.write(struct.pack('<4i',144+FORMATS.index(mode),dim,m,batch)+blob+x.tobytes())
            p.stdin.flush()
            y=np.frombuffer(p.stdout.read(4*m*batch),'<f4').reshape(batch,m)
            target=x@w.T
            d=(y-target).astype('d')
            rel=np.linalg.norm(d)/np.linalg.norm(target.astype('d'))
            bad=int((np.abs(d)>=1.e-10).sum()) if dim==32 else None
            rows.append(dict(mode=mode,in_features=dim,out_features=m,batch=batch,max_abs=float(np.max(abs(d))),
                   abs_rms=np.mean(d*d)**.5,rel_rms=rel,decoded_unequal=bad))
            print(mode,dim,'rel',round(float(rel),9),'bad',bad,flush=True)
            if not (rel<=.01 and (bad==0 or bad is None)):raise RuntimeError('linear check')
    p.stdin.close()
    if p.wait()!=0:raise RuntimeError('worker failure')
    label=arch+('-selected' if '--selected' in sys.argv else '')
    atomic(Path('results')/f'ggml-linear-{label}.json',rows)
if __name__=='__main__':test(sys.argv[1])
