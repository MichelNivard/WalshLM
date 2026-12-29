"""Write safe standalone projections, instantiate without source weights and select an explicit backend."""
import json,shutil,tempfile,os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from . import codec
from .queue import sha, atomic, read
from contextlib import ExitStack,contextmanager

CONFIG_FILES=('config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json',
              'generation_config.json','chat_template.jinja','vocab.json','merges.txt','added_tokens.json')

@contextmanager
def source_tensors(src):
    index=src/'model.safetensors.index.json'
    with ExitStack() as stack:
        tensors={}
        for name in sorted(set(read(index)['weight_map'].values()) if index.exists() else ['model.safetensors']):
            if Path(name).name!=name: raise ValueError('bad shard name')
            f=stack.enter_context(safe_open(src/name,framework='pt',device='cpu'))
            for k in f.keys():
                if k in tensors: raise ValueError('duplicate key')
                tensors[k]=f
        yield tensors

def export(src,dest,mode,projection,provenance):
    src,dest=Path(src),Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(dest)
    work=Path(tempfile.mkdtemp(dir=dest.parent,prefix='.pending-'))
    for name in CONFIG_FILES:
        if (src/name).is_file(): shutil.copyfile(src/name,work/name)
    cfg=read(src/'config.json')
    tensors={}
    info={}
    param_count=0
    projection_count=0
    payload_size=0
    with source_tensors(src) as f:
        for k in sorted(f):
            v=f[k].get_tensor(k)
            if k=='lm_head.weight' and cfg['tie_word_embeddings']:
                assert torch.equal(v,f['model.embed_tokens.weight'].get_tensor('model.embed_tokens.weight'))
                continue
            param_count+=v.numel()
            if k.endswith('_proj.weight'):
                b=projection(k,v)
                payload_size+=len(b)
                projection_count+=v.numel()
                info[k]=dict(shape=list(v.shape),bytes=len(b))
                tensors[k]=torch.from_numpy(np.frombuffer(b,dtype='u1').copy())
            else:
                tensors[k]=v.clone()
    assert len(info)==cfg['num_hidden_layers']*7
    save_file(tensors,str(work/'packed.safetensors'))
    raw=sum(v.numel()*v.element_size() for v in tensors.values())
    manifest=dict(version=1,mode=mode,projections=info,provenance=provenance,params=param_count,
                  projection_count=projection_count,projection_bytes=payload_size,raw_bytes=raw,
                  file_bytes=(work/'packed.safetensors').stat().st_size,
                  sha256={p.name:sha(p) for p in work.iterdir()})
    atomic(work/'walshlm.json',manifest)
    os.rename(work,dest)
    return manifest

def load(path,backend='cpu-reference',device='cpu',version=1):
    from transformers import AutoConfig,AutoModelForCausalLM,GenerationConfig
    from transformers.modeling_utils import no_init_weights
    if backend not in ('cpu-reference','triton','decoded'): raise ValueError('unknown backend')
    dev=torch.device(device)
    if backend=='triton' and (dev.type!='cuda' or not torch.version.hip): raise ValueError('ROCm device required')
    if backend=='cpu-reference' and dev.type!='cpu': raise ValueError('CPU required')
    path=Path(path)
    meta=read(path/'walshlm.json')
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
    if mode=='seedlm':
        if backend!='decoded': raise ValueError('the paper control supports decoded scoring only')
        from .seedlm import basis,decode
        u,_=basis()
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
                    if mode=='seedlm': w=decode(np.frombuffer(blob,'<u4'),u).reshape(p.shape)
                    else: w=codec.decode(mode,blob,p.shape)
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
