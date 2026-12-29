"""Private oracle tests against the verified archive."""
from pathlib import Path
import sys,struct,json
import numpy as np
from walshlm import codec as c
root=Path('.local/work/SmolLM2-calibration-study/experiment').resolve()
sys.path.insert(0,str(root))
from grid_recipes import load_grid as g
import nv
info=g.source_info(root/'source')
records=[]
for tag,mode in [('gar16','w4'),('gtr16','pair')]:
    for j,(name,blob,bf) in enumerate(g.projections(tag,root/'source')):
        if j not in (0,3,6,105,109,203,209): continue
        x=g.original(info,name)
        s=struct.unpack_from('<f',blob)[0]
        ids=np.frombuffer(blob,'u1',offset=4).reshape(-1,c.BLOCK_BYTES[mode])[:,:2].copy().view('<u2').ravel()
        ours=c.encode(mode,x,ids,s)
        decoded=c.bf16(c.decode(mode,blob))
        r=dict(mode=mode,name=name,n=x.size,byte_diffs=sum(i!=j for i,j in zip(blob,ours)),bf16_diffs=int((decoded.reshape(bf.shape)!=bf).sum()))
        records.append(r)
        if mode=='w4':
            w=x.astype('f').reshape(-1,16)
            a=abs(w).max(1)
            mul=np.float32(a.max()/(6.*448))
            bs=nv.rne(a/np.float32(6.)/mul,nv.fp8)
            scale=(nv.fp8[bs]*mul)[:,None]
            q=nv.rne(np.divide(abs(w),scale,out=np.zeros_like(w),where=scale!=0),nv.fp4)
            expected=np.copysign(nv.fp4[q]*scale,w)
            packed=c.encode('nv',w)
            pred=c.decode('nv',packed)
            assert np.array_equal(expected.view('u4'),pred.view('u4'))
            records.append(dict(mode='nv',name=name,n=x.size,bf16_diffs=0))
Path('results/codec-parity.json').write_text(json.dumps(records,indent=2)+'\n')
print(len(records),sum(r['n'] for r in records),sum(r.get('byte_diffs',0) for r in records),sum(r['bf16_diffs'] for r in records))
