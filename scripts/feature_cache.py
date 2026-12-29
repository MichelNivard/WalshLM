"""Teacher features for layer screening only, stored as second moments on private disk."""
from pathlib import Path
import math,sys,os
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from walshlm.queue import atomic,read,sha,ident
from walshlm.data import calibration,development
from walshlm.dev import grouped,batchify

@torch.inference_mode()
def prepare(key):
    src=Path('.local/models')/key
    root=Path('.local/features')/key
    root.mkdir(exist_ok=True,parents=True)
    split=Path('.local/splits')/key
    dev=next(split.glob('dev-*-9377.npy'))
    cal=next(split.glob('cal-*-1729.npy'))
    spec=dict(key=key,data={p.name:sha(p) for p in (src/'model.safetensors',dev,cal,Path(__file__),
              Path('walshlm/dev.py'),Path('walshlm/data.py'))},precision='cpu-bf16',torch=str(torch.__version__))
    run=ident(spec)
    dest=root/(run+'.safetensors')
    if dest.exists() and dest.with_suffix('.json').exists():
        check=read(dest.with_suffix('.json'))
        if check['sha']!=sha(dest) or check['spec']!=spec:raise ValueError('bad features')
        return dest
    torch.set_num_threads(3)
    model=AutoModelForCausalLM.from_pretrained(src,local_files_only=True,torch_dtype=torch.bfloat16,
                                              attn_implementation='sdpa').eval()
    depth=model.config.num_hidden_layers
    out={}
    stats={}
    for part in ('cal','dev'):
        if part=='cal':data=calibration(key,1729,8192)
        else:
            data=development(key)
            rng=np.random.default_rng(576)
            order=rng.permutation(len(data))
            lengths=np.cumsum([len(data[j][1]) for j in order])
            data=[data[j] for j in order[:np.searchsorted(lengths,8192)+1]]
        counts=sum(len(x) for r,x in data)
        stats[part]=counts
        hooks=[]
        def record(name):
            def hook(module,args):
                features=args[0][valid.bool()].float()
                h=features.T@features
                if name not in out:out[name]=h.double()
                else:out[name]+=h.double()
            return hook
        for layer in (0,depth//2,depth-1):
            for proj in ('self_attn.q_proj','mlp.down_proj'):
                name=f'model.layers.{layer}.{proj}'
                hooks.append(model.get_submodule(name).register_forward_pre_hook(record(part+'.'+name+'.weight')))
        for b in grouped(data,limit=2048):
            x,valid=batchify(data,b,'cpu')
            model.model(input_ids=x[:,:,0],attention_mask=valid,use_cache=False)
        for hook in hooks:hook.remove()
        for k in out:
            if k.startswith(part+'.'):out[k]=(out[k]/counts).float()
        print(key,part,counts,flush=True)
    tmp=dest.with_suffix('.tmp')
    save_file(out,str(tmp))
    tmp.replace(dest)
    atomic(dest.with_suffix('.json'),dict(spec=spec,sha=sha(dest),stats=stats))
    return dest
if __name__=='__main__':
    for k in sys.argv[1:]:print(prepare(k).stem,flush=True)
