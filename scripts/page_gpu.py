"""Cross-check GPU allocation and actual page bytes against the independent CPU enumeration."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from walshlm import fit,page,pagestep,ratefit,screen
from walshlm.queue import atomic,read,sha

@torch.inference_mode()
def run(key):
    source=Path('.local/models')/key/'model.safetensors'
    info=read(Path('results')/('tails-'+key+'.json'))
    data=read(Path('results')/('variable-'+key+'.json'))
    table=fit.table('cuda')
    records=[]
    with safe_open(source,framework='pt',device='cpu') as src:
        for i,row in enumerate(data['records']):
            k,j,mode=row['name'],row['page'],row['mode']
            w=src.get_tensor(k).view(-1,32,32)[j:j+1].cuda()
            scale=float(np.float32(info['matrices'][k]['rms']))
            ids,ex,val=pagestep.exact(w,scale,mode)
            np.testing.assert_allclose(float(val.item()),row['variable'],atol=1.e-7,rtol=1.e-4)
            legacy=screen.screen(w[0].float(),scale,(mode,))[mode][0].short()
            actual,extra,flag=pagestep.select(w[0],legacy,scale,mode)
            if flag and (not torch.equal(ex,extra) or not torch.equal(ids,actual)):raise ValueError('inconsistent')
            for sel,e in [(ids,ex),(actual,extra)]:
                proposal=ratefit.initialize(w[0],mode,sel,table,scale,e)
                blob=ratefit.pack(proposal,e)
                check=torch.from_numpy(page.decode(mode,blob,w[0].shape)).float().bfloat16()
                torch.testing.assert_close(check,proposal.weight.cpu(),rtol=0.,atol=1.e-10)
            y=page.decode(mode,blob,w[0].shape)
            loss=float(np.square(y-w[0].float().cpu().numpy()).sum())
            records.append(dict(name=k,kind=row['kind'],mode=mode,index=j,absolute=loss,flag=flag,
                optimal=row['variable'],ratio=loss/row['variable'],marked=int((extra>0).sum()),oracle=int((ex>0).sum())))
            if i%6==5:print(key,i+1,max(r['ratio'] for r in records),flush=True)
    atomic(Path('results')/('page-gpu-'+key+'.json'),dict(key=key,rows=records,
        code={f:sha(f) for f in ('scripts/page_gpu.py','walshlm/ratefit.py','walshlm/pagestep.py',
              'walshlm/screen.py','walshlm/page.py','walshlm/fit.py','walshlm/codec.py')}))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
