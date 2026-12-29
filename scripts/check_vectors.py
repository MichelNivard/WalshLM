"""Verify the shell-based screen versus all 256 masks on the stratified vector panel."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch,time,json
from walshlm.queue import atomic,read,sha
from walshlm import fit,refine,codec
from walshlm.vector_screen import shortlist,rank

@torch.inference_mode()
def run():
    tab=fit.table('cuda')
    records=[]
    for panel in sorted(Path('results').glob('vectors-SmolLM2-135M*.json')):
        data=read(panel)
        key=data['spec']['key']
        source=Path('.local/models')/key/'model.safetensors'
        if sha(source)!=data['spec']['model']:raise ValueError('input')
        with safe_open(source,framework='pt',device='cpu') as src:
            for name in sorted(set(r['matrix'] for r in data['rows'])):
                rows=[r for r in data['rows'] if r['matrix']==name and r['mode']=='d4x']
                w=src.get_tensor(name)
                scale=fit.matrix_scale(w,'d4x')
                x=w.reshape(-1,32)[[r['index'] for r in rows]].cuda()
                ref=torch.tensor([r['selector'] for r in rows],device=x.device)
                allids=torch.arange(256,device=x.device)[None,:].expand(len(x),-1)
                full=rank(x,allids,scale,tab)[:,0]
                ids=shortlist(x,scale,tab,32)
                best,q=refine.propose(x,full[:,None],scale,'d4x',tab)
                exact=(best.squeeze(1).float()-x.float()).square().sum(1)
                blob=codec.serialize('d4x',scale,full.cpu().numpy(),q.squeeze(1).cpu().numpy())
                restored=torch.from_numpy(codec.decode('d4x',blob)).float().bfloat16()
                torch.testing.assert_close(restored,best.squeeze(1).cpu(),rtol=0.,atol=1.e-10)
                t=w.reshape(-1,32)[:4096].cuda()
                shortlist(t,scale,tab)
                torch.cuda.synchronize()
                start=time.perf_counter()
                shortlist(t,scale,tab)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                for count in (1,4,8,16,32):
                    chosen=ids[:,:count]
                    top=rank(x,chosen,scale,tab)[:,0]
                    val,_=refine.propose(x,top[:,None],scale,'d4x',tab)
                    loss=(val.squeeze(1).float()-x.float()).square().sum(1)
                    if (loss<exact-1.e-8).any():raise ValueError('full comparison')
                    records.append(dict(key=key,name=name,n=len(x),keep=count,screen_4096_seconds=seconds,
                        hits=int((chosen==full[:,None]).any(-1).sum()),float_oracle_agree=int((full==ref).sum()),
                        sse=float(loss.sum()),best_sse=float(exact.sum())))
                print(key,name,records[-3],flush=True)
    atomic(Path('results/vector-screen.json'),records)
if __name__=='__main__':run()
