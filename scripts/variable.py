"""Typical and extreme complete pages, with physical encoding checks."""
from pathlib import Path
import numpy as np
import sys,time
import torch
from safetensors import safe_open
from walshlm import variable as v
from walshlm.queue import atomic,ident,sha,read

def run(key):
    source=Path('.local/models')/key/'model.safetensors'
    info=read(Path('results')/('tails-'+key+'.json'))
    n=read(Path('results')/('source-'+key+'.json'))['layers']
    spec=dict(key=key,seed=5969,weights=info['weights'],code={k:sha(k) for k in [
        'scripts/variable.py','walshlm/codec.py','walshlm/variable.py','walshlm/wide.py']})
    root=Path('.local/variable')/ident(spec)
    rng=np.random.default_rng(spec['seed'])
    records=[]
    with safe_open(source,framework='pt',device='cpu') as src:
        for i in (0,n//2,n-1):
            for name in ('self_attn.o_proj','mlp.down_proj'):
                k=f'model.layers.{i}.{name}.weight'
                pages=src.get_tensor(k).view(-1,32,32)
                scale=float(np.float32(info['matrices'][k]['rms']))
                for kind,j in [('peak',info['matrices'][k]['top_index'][0]//32),('typical',int(rng.integers(len(pages))))]:
                    for mode in ('w4','pair','w2'):
                        if Path('.local/STOP').exists():return
                        dst=root/f'{k}-{kind}-{mode}.json'
                        if not dst.exists():
                            start=time.monotonic()
                            result=v.compare(mode,pages[j].float().numpy(),scale)
                            atomic(dst,dict(**result,mode=mode,name=k,kind=kind,page=j,seconds=time.monotonic()-start))
                        r=read(dst)
                        if r['flags']+r['exponent_bits']+r['selector_bits']!=512:raise ValueError('accounting')
                        records.append(r)
                        print(key,k,kind,mode,r['marked'],r['variable']/r['wide'],flush=True)
    atomic(Path('results')/('variable-'+key+'.json'),dict(spec=spec,records=records))
if __name__=='__main__':
    torch.set_num_threads(1)
    for key in sys.argv[1:]:run(key)
