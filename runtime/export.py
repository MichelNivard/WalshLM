"""Rewrap a checked WalshLM artifact in the pinned GGUF dialect, verify every matrix."""
from pathlib import Path
import argparse,sys,json
import numpy as np
from safetensors import safe_open
from walshlm.queue import sha, read
from .adapt import name,UPSTREAM
from walshlm.codec import GROUP,BLOCK_BYTES

def order(shape, key, cfg):
    rows=np.arange(shape[0])
    if key.endswith(('q_proj.weight','k_proj.weight')):
        heads=cfg['num_attention_heads'] if key.endswith('q_proj.weight') else cfg['num_key_value_heads']
        rows=rows.reshape(heads,2,-1).swapaxes(1,2).reshape(-1)
    return rows

def logical_layout(mode,shape,key,cfg):
    if mode.endswith('-page'):
        if shape[0]*shape[1]%1024:raise ValueError('incomplete page')
        if shape[1]%1024 and key.endswith(('q_proj.weight','k_proj.weight')):
            if cfg['hidden_size']//cfg['num_attention_heads']!=64:raise ValueError('unexpected head dim')
            return mode+'-rope',np.arange(shape[0])
    return mode,order(shape,key,cfg)

def export(tree,path,template,out):
    sys.path.insert(0,str(tree/'gguf-py'))
    import gguf
    meta=read(path/'walshlm.json')
    cfg=read(path/'config.json')
    for f,h in meta['sha256'].items():
        if Path(f).name!=f or sha(path/f)!=h:raise ValueError(f)
    if out.exists():raise FileExistsError(out)
    mode=meta['mode']
    base=mode.split('-')[0]
    dtype=getattr(gguf.GGMLQuantizationType,name(mode))
    reader=gguf.GGUFReader(template)
    tmp=out.with_suffix('.partial')
    architecture=reader.get_field('general.architecture').contents()
    if architecture!='llama':raise ValueError('architecture')
    writer=gguf.GGUFWriter(tmp,architecture)
    for k,f in reader.fields.items():
        if k.startswith('GGUF.') or k in ('general.architecture','general.file_type'):continue
        writer.add_key_value(k,f.contents(),f.types[0],sub_type=f.types[-1] if len(f.types)>1 else None)
    writer.add_file_type(int(dtype))
    writer.add_string('walshlm.llama_revision',UPSTREAM)
    writer.add_string('walshlm.packed_sha256',meta['sha256']['packed.safetensors'])
    names=gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA,cfg['num_hidden_layers'])
    projected={names.get_name(k,try_suffixes=('.weight',)):k for k in meta['projections']}
    if None in projected or len(projected)!=7*cfg['num_hidden_layers']:raise ValueError('mapping')
    total=0
    with safe_open(path/'packed.safetensors',framework='pt',device='cpu') as src:
        others={names.get_name(k,try_suffixes=('.weight',)):k for k in src.keys() if k not in meta['projections']}
        if set(others)|set(projected)!={t.name for t in reader.tensors}:raise ValueError('missing tensors')
        for t in reader.tensors:
            if t.name not in projected:
                import torch
                v=src.get_tensor(others[t.name])
                ref=v.float().numpy() if t.tensor_type==gguf.GGMLQuantizationType.F32 else v.view(torch.uint16).numpy()
                if ref.tobytes()!=t.data.tobytes():raise ValueError('template mismatch '+t.name)
                writer.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
                continue
            k=projected[t.name]
            shape=meta['projections'][k]['shape']
            if list(t.shape[::-1])!=shape or shape[1]%32:raise ValueError('shape')
            data=src.get_tensor(k).numpy()
            gain=data[:4].view('<f4')
            if not (np.isfinite(gain[0]) and gain[0]>0):raise ValueError('gain')
            raw=data[4:].reshape(shape[0],shape[1]//GROUP[base]*BLOCK_BYTES[base])
            storage,permutation=logical_layout(mode,shape,k,cfg)
            writer.add_tensor(t.name,raw[permutation],raw_dtype=getattr(gguf.GGMLQuantizationType,name(storage)))
            writer.add_tensor(t.name.removesuffix('weight')+'scale',gain)
            total+=data.nbytes
        if total!=meta['projection_bytes']:raise ValueError('payload accounting')
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        check=gguf.GGUFReader(tmp)
        saved={t.name:t for t in check.tensors}
        for n,k in projected.items():
            shape=meta['projections'][k]['shape']
            storage,permutation=logical_layout(mode,shape,k,cfg)
            expected=getattr(gguf.GGMLQuantizationType,name(storage))
            if list(saved[n].shape[::-1])!=shape or saved[n].tensor_type!=expected:raise ValueError('type')
            inverse=np.argsort(permutation)
            blob=saved[n.removesuffix('weight')+'scale'].data.tobytes()+saved[n].data[inverse].tobytes()
            if blob!=src.get_tensor(k).numpy().tobytes():raise ValueError('incorrect round trip')
    tmp.replace(out)
    payload=sum(t.data.nbytes for t in check.tensors)
    print(json.dumps(dict(file=out.name,sha256=sha(out),mode=mode,matrices=len(projected),projection_bytes=total,
          file_bytes=out.stat().st_size,other_tensor_bytes=payload-total,metadata_and_padding=out.stat().st_size-payload,
          file_bits_per_parameter=8*out.stat().st_size/meta['params'],round_trip=True)))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ('tree','path','template','out'):a.add_argument(k,type=Path)
    export(**vars(a.parse_args()))
