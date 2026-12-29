"""Open original and range-adaptive models from a single self-contained directory."""
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from . import codec,model as model_io,wide,page
from .queue import read,sha

RANGED=tuple(m+'-wide' for m in wide.MODES)+page.MODES

def decode(mode,blob,shape=None):
    if mode not in RANGED:return codec.decode(mode,blob,shape)
    base,kind=mode.split('-')
    return (wide if kind=='wide' else page).decode(base,blob,shape)

def load(path,backend='cpu-reference',device='cpu',version=1):
    from transformers import AutoConfig,AutoModelForCausalLM,GenerationConfig
    from transformers.modeling_utils import no_init_weights
    if backend not in ('cpu-reference','triton','decoded'): raise ValueError('unknown backend')
    dev=torch.device(device)
    if backend=='triton' and (dev.type!='cuda' or not torch.version.hip): raise ValueError('ROCm device required')
    if backend=='cpu-reference' and dev.type!='cpu': raise ValueError('CPU required')
    path=Path(path)
    meta=read(path/'walshlm.json')
    if meta['mode'] not in RANGED:return model_io.load(path,backend,device,version)
    if meta['version']!=1: raise ValueError('unsupported file')
    for file,h in meta['sha256'].items():
        if Path(file).name!=file or sha(path/file)!=h: raise ValueError(f'file integrity failure {file}')
    cfg=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    if cfg.model_type!='llama': raise ValueError('expected Llama architecture')
    with no_init_weights():
        model=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    expected=set(model.state_dict())
    if cfg.tie_word_embeddings: expected.discard('lm_head.weight')
    mode=meta['mode']
    with safe_open(path/'packed.safetensors',framework='pt',device='cpu') as src,torch.no_grad():
        if set(src.keys())!=expected or set(meta['projections'])!={k for k in expected if k.endswith('_proj.weight')}:
            raise ValueError('incomplete model')
        for k in sorted(expected):
            v=src.get_tensor(k)
            p=model.get_parameter(k)
            if k in meta['projections']:
                entry=meta['projections'][k]
                if v.dtype!=torch.uint8 or list(p.shape)!=entry['shape'] or v.numel()!=entry['bytes']:
                    raise ValueError('invalid projection')
                blob=v.numpy().tobytes()
                if backend=='decoded':
                    w=decode(mode,blob,p.shape)
                    p.copy_(torch.from_numpy(w).float().bfloat16())
                else:
                    from .packed import PackedLinear
                    parent,leaf,_=k.rsplit('.',2)
                    setattr(model.get_submodule(parent),leaf,PackedLinear(mode,blob,tuple(p.shape),version))
            else:
                if v.shape!=p.shape or v.dtype!=p.dtype: raise ValueError('unexpected parameter '+k)
                p.copy_(v)
    model.tie_weights()
    if cfg.tie_word_embeddings and model.lm_head.weight.data_ptr()!=model.model.embed_tokens.weight.data_ptr():
        raise ValueError('lost tied weights')
    if (path/'generation_config.json').exists():
        model.generation_config=GenerationConfig.from_pretrained(path,local_files_only=True)
    model.walshlm_backend=backend
    return model.eval().to(dev)
