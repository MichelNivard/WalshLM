"""Initial development probes. Match runtime and decoded inputs, expose every large-margin change."""
from collections import Counter
import json,sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from walshlm.data import development
from walshlm.model import load
from walshlm.metrics import score,summarize
from walshlm.queue import atomic,read,sha
from .client import Worker

def compare(y,t):
    v=t.topk(2).values
    margin=v[:,0]-v[:,1]
    flipped=y.argmax(-1)!=t.argmax(-1)
    rel=float((y-t).norm()/t.norm())
    large=int((margin[flipped]>.5).sum())
    return dict(relative_rms=rel,top1_changes=int(flipped.sum()),count=len(t),margin_over_half=large,
           changed_margins=margin[flipped].tolist(),flag=rel>.02 or large>0)

@torch.inference_mode()
def run(arch,key):
    ctrl=arch=='cpu'
    ckpt=Path('.local/models')/key
    chat=key.endswith('Instruct')
    index,a=next((i,x[:96]) for i,(_,x) in enumerate(development(key)) if len(x)>=96 and
                 (not chat or x[:96,1].sum()>=24))
    ids=torch.from_numpy(a[:,0].copy()).long()
    mask=torch.from_numpy(a[:,1].copy()).bool() if chat else torch.ones_like(ids,dtype=torch.bool)
    base=AutoModelForCausalLM.from_pretrained(ckpt,local_files_only=True,torch_dtype=torch.bfloat16,
                      attn_implementation='sdpa').eval()
    def logits(m):return m(input_ids=ids[None,:],use_cache=False).logits[0].float()
    teacher=logits(base)
    def metrics(x):return summarize(score(x,teacher,ids,mask))
    rows=[]
    for mode in ('bf16','nv','w2','pair','w4'):
        if mode=='bf16':target=teacher
        else:target=logits(load(Path('.local/initial')/key/mode,'decoded'))
        model=Path('.local/gguf')/(key+'-'+mode+'.gguf')
        log=Path('.local/logs')/f'ggml-{arch}-{key}-{mode}.log'
        with Worker(f'.local/build-{arch}/bin',model,log,ngl=0 if ctrl else 99,ctx=512,verify=True) as w:
            x=ids.numpy()
            y=torch.from_numpy(w.run(x)[0].copy())
            v=w.run(x[:-4])
            greedy=[]
            for token in x[-4:]:
                v=w.run([token],reset=False)
                greedy.append(v[0,0])
            z=torch.from_numpy(np.stack(greedy))
        buffers=Counter(line.split()[-1] for line in log.read_text().splitlines() if line.startswith('walsh_weight '))
        if mode!='bf16' and sum(buffers.values())!=base.config.num_hidden_layers*7:raise ValueError(buffers)
        cpu_fallback=not ctrl and any('CPU' in k for k in buffers)
        row=dict(key=key,mode=mode,sha256=sha(model),dev_index=index,runtime=arch,buffers=dict(buffers),
                 cpu_fallback=cpu_fallback,kg=compare(z,y[-4:]),drift=compare(y,target),
                 metrics=metrics(y),decoded_metrics=metrics(target))
        rows.append(row)
        print(key,mode,row['drift']['relative_rms'],row['drift']['margin_over_half'],row['kg']['relative_rms'],buffers,flush=True)
    atomic(Path('results')/f'probe-ggml-{arch}-{key}.json',rows)
if __name__=='__main__':
    torch.set_num_threads(2)
    for k in ('SmolLM2-135M','SmolLM2-135M-Instruct'):run(sys.argv[1],k)
