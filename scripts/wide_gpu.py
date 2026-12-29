"""Verify the GPU selector partition, proposal levels and reranking rule against exhaustive CPU probes."""
from pathlib import Path
import math,sys
import numpy as np
import torch
from walshlm import fit,wide,widestep as ws,screen
from walshlm.queue import atomic,read,sha
from scripts.wide_check import sample

@torch.inference_mode()
def check(key):
    table=fit.table('cuda')
    records=[]
    data=list(sample(key))
    order={k for k,_,_,_,_ in data}
    for mode in wide.MODES:
        for name in sorted(order):
            rows=[r for r in data if r[0]==name]
            scale=rows[0][-1]
            x=torch.tensor(np.stack([r[3] for r in rows]),device='cuda')
            ids,errs=ws.search(x,scale,mode)
            legacy=screen.screen(x,scale,(mode,))[mode][0].short()
            actual,count=ws.rerank(x,legacy,scale,mode)
            initial=ws.initialize(x.bfloat16(),mode,actual,table,scale)
            blob=initial.bytes()
            check=torch.from_numpy(wide.decode(mode,blob,x.shape)).float().bfloat16()
            torch.testing.assert_close(check,initial.weight.cpu(),rtol=0.,atol=1.e-10)
            for i,(_,label,index,w,_) in enumerate(rows):
                oracle=wide.exhaustive(mode,w,scale)
                selected=ids[i].cpu().numpy()
                best=int(actual[i,0])&65535
                ref=oracle.min()
                regret=(oracle[best]-ref)/max(ref,1.e-16)
                np.testing.assert_allclose(oracle[selected],errs[i].cpu().numpy(),rtol=.0005,atol=1.e-7)
                if oracle[selected[0]]-ref>max(1.e-7,1.e-4*ref):raise ValueError('partition search')
                records.append(dict(name=name,kind=label,index=index,mode=mode,top=best,
                    regret=regret,exact=bool(regret<1.e-5),top128_recall=len(set(selected)&set(oracle.argsort()[:128]))/128))
        print(key,mode,len(records),max(r['regret'] for r in records),flush=True)
    atomic(Path('results')/('wide-gpu-'+key+'.json'),dict(key=key,rows=records,
        code={f:sha(f) for f in ('scripts/wide_gpu.py','scripts/wide_check.py','walshlm/widestep.py',
              'walshlm/screen.py','walshlm/wide.py','walshlm/fit.py','walshlm/codec.py')}))
if __name__=='__main__':
    for key in sys.argv[1:]:check(key)
