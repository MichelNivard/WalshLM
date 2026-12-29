"""Length, source mix and prompt importance treatments. All use training data only."""
from pathlib import Path
import numpy as np
import torch
from .data import calibration
from .queue import read,sha
from .chat import Dialogue

def private(key,variant):
    if variant not in ('short','long','extension','continuations'):raise ValueError(variant)
    path=Path('.local/variants')/key/(variant+'.npy')
    meta=read(path.with_suffix('.json'))
    if sha(path)!=meta['stats']['sha256'] or meta['stats']['key']!=key:raise ValueError('bad split')
    v=np.load(path,allow_pickle=False)
    i=0
    for r in meta['rows']:
        yield r,v[i:i+r['tokens']]
        i+=r['tokens']
    if i!=len(v):raise ValueError('split length')

def take(items,n):
    out=[]
    for r,x in items:
        if n==0:break
        x=x[:n]
        out.append((r,x))
        n-=len(x)
    if n:raise ValueError('insufficient data')
    return out

def samples(cfg):
    key,seed=cfg['key'],cfg['seed']
    n=8192*max(cfg['A'],cfg['B'])
    kind=cfg.get('variant','default')
    if kind=='mixed':
        # Use complete 1,024-token prose units and independent chat sequences.
        # Avoid splitting chats at slot boundaries. Tail cuts only at the two budget caps.
        if cfg['A']!=cfg['B']:raise ValueError('equal per-stage budgets required for mixtures')
        prose=calibration(key,seed,n//2,True)
        chat=calibration(key,seed,n//2)
        return prose+chat
    if kind in ('short','long','segmented','continuations'):
        if seed!=1729:raise ValueError('secondary data are for draw 1729')
        original=take(private(key,'long' if kind=='segmented' else kind),n)
        if kind!='segmented':return original
        return [(r,x[j:j+1024]) for r,x in original for j in range(0,len(x),1024)]
    if kind!='default':raise ValueError(kind)
    if n<=262144:return calibration(key,seed,n,cfg.get('prose',False))
    if seed!=1729 or n>524288 or cfg.get('prose',False):raise ValueError('missing large extension')
    return calibration(key,seed,262144)+take(private(key,'extension'),n-262144)

def hybrid(a,emphasis=False):
    return Dialogue(a[:,0],*[a[:,i].astype(bool) for i in range(1,4)]).weights('hybrid',emphasis)

def reweight(a,received,shuffle,rng,emphasis=False):
    base=hybrid(a,emphasis)
    candidates=np.flatnonzero(base==.25)
    mass=np.asarray(received,dtype='d')[candidates]
    if len(candidates) and mass.sum()>0:
        if shuffle:rng.shuffle(mass)
        old=base.sum(dtype=np.float64)
        base[candidates]=.125+.125*len(candidates)*mass/mass.sum()
        if not np.isclose(base.sum(dtype=np.float64),old,rtol=1.e-6):raise ValueError('prompt mass')
    return base

@torch.inference_mode()
def attention_importance(model,data,shuffle,seed,emphasis=False):
    """Use only the BF16 teacher, measuring attention from predictors of assistant starts."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
    rng=np.random.default_rng(seed)
    layers=model.model.layers
    select=(0,len(layers)//2,len(layers)-1)
    device=next(model.parameters()).device
    result=[]
    hooks=[]
    def measure(module,args,kwargs):
        h=kwargs['hidden_states']
        dims=(*h.shape[:-1],-1,module.head_dim)
        q=module.q_proj(h).view(dims).transpose(1,2)
        k=module.k_proj(h).view(dims).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,*kwargs['position_embeddings'])
        k=repeat_kv(k,module.num_key_value_groups)
        scores=(q[:,:,target,:].float()@k.float().transpose(-1,-2))*module.scaling
        invalid=torch.arange(h.shape[1],device=device)[None,:]>target[:,None]
        received.add_(scores.masked_fill(invalid,-torch.inf).softmax(-1).mean((0,1)).sum(0))
    try:
        for i in select:hooks.append(layers[i].self_attn.register_forward_pre_hook(measure,with_kwargs=True))
        for _,a in data:
            t=np.flatnonzero(a[1:,2])
            if not len(t):
                result.append(hybrid(a,emphasis))
                continue
            target=torch.tensor(t,device=device)
            received=torch.zeros(len(a),device=device)
            model.model(input_ids=torch.tensor(a[:,0],device=device,dtype=torch.long)[None,:],use_cache=False)
            result.append(reweight(a,received.cpu().numpy(),shuffle,rng,emphasis))
    finally:
        for h in hooks:h.remove()
    return np.concatenate(result)
