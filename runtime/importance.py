"""Generate diagonal importance from real 1× calibration activations for IQ baselines."""
from pathlib import Path
import struct,sys,time,os
import torch,numpy as np
from transformers import AutoModelForCausalLM
from walshlm.queue import atomic,read,sha,ident
from walshlm.data import calibration
from walshlm.dev import grouped,batchify
from .conventional import ROOT,TREE

@torch.inference_mode()
def prepare(key,device):
    sys.path.insert(0,str(TREE/'gguf-py'))
    import gguf
    src=Path('.local/models')/key
    cfg=read(src/'config.json')
    names=gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA,cfg['num_hidden_layers'])
    f=ROOT/(key+'.imatrix')
    info=Path('results')/('importance-'+key+'.json')
    cal=next((Path('.local/splits')/key).glob('cal-*-1729.npy'))
    spec=dict(key=key,data={p.name:sha(p) for p in (src/'model.safetensors',cal,cal.with_suffix('.json'),
              Path(__file__),Path('walshlm/dev.py'),Path('walshlm/data.py'))},device=device,dtype='bf16',
              torch=str(torch.__version__),seed=1729,count=8192)
    if read(Path('results')/('source-'+key+'.json'))['sha256']['model.safetensors']!=spec['data']['model.safetensors']:
        raise ValueError('source weights')
    if info.exists():
        r=read(info)
        if r['spec']!=spec or r['sha256']!=sha(f):raise ValueError('wrong importance matrix')
        return
    start=time.monotonic()
    data=calibration(key,spec['seed'],spec['count'])
    if sum(len(x) for r,x in data)!=8192:raise ValueError('calibration count')
    model=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                     local_files_only=True).eval().to(device)
    sums={}
    counts={}
    hooks=[]
    def record(name):
        def hook(module,args):
            features=args[0].reshape(-1,args[0].shape[-1]).index_select(0,where)
            sums[name].add_(features.float().square().sum(0,dtype=torch.float64))
            counts[name]+=len(features)
        return hook
    for full,module in model.named_modules():
        if not full.endswith('_proj'):continue
        name=names.get_name(full+'.weight',try_suffixes=('.weight',))
        if not name or name in sums:raise ValueError('mapping')
        sums[name]=torch.zeros(module.in_features,dtype=torch.float64,device=device)
        counts[name]=0
        hooks.append(module.register_forward_pre_hook(record(name)))
    if len(hooks)!=cfg['num_hidden_layers']*7:raise ValueError('missing matrix')
    for batch in grouped(data):
        if Path('.local/STOP').exists():raise SystemExit('stop')
        x,valid=batchify(data,batch,device)
        where=valid.flatten().nonzero().flatten()
        model.model(input_ids=x[:,:,0],attention_mask=valid,use_cache=False)
    for h in hooks:h.remove()
    if set(counts.values())!={8192}:raise ValueError('coverage')
    work=f.with_suffix('.pending')
    with work.open('wb') as out:
        out.write(struct.pack('<i',len(sums)))
        for k in sorted(sums):
            v=sums[k].float().cpu().numpy().astype('<f4')
            if not np.isfinite(v).all() or np.any(v<0) or not v.any():raise ValueError('importance')
            b=k.encode()
            out.write(struct.pack('<i',len(b))+b+struct.pack('<ii',counts[k],len(v))+v.tobytes())
        tag=('walshlm-1x-'+key).encode()
        out.write(struct.pack('<ii',1,len(tag))+tag)
        out.flush()
        os.fsync(out.fileno())
    if f.exists() and sha(f)!=sha(work):raise ValueError('previous imatrix differs')
    work.replace(f)
    atomic(info,dict(spec=spec,sha256=sha(f),tensors=len(sums),seconds=time.monotonic()-start,
        assistant_tokens=int(sum(x[:,1].sum() for r,x in data)),size=f.stat().st_size))
    print(key,len(sums),sha(f),flush=True)

if __name__=='__main__':
    for key in sys.argv[2:]:prepare(key,sys.argv[1])
