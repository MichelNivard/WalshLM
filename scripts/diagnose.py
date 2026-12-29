"""Separate packed decode, reductions and attention/cache effects on the integration probe."""
import json,sys,gc
from pathlib import Path
import numpy as np
import torch,triton
import triton.language as tl
from walshlm.model import load
from walshlm.packed import _block,_linear,PackedLinear
from walshlm.chat import render,prompt
from transformers import AutoTokenizer

@triton.jit
def _extract(P,S,M,B,Out,L,MODE:tl.constexpr,W:tl.constexpr):
    ix=tl.program_id(0)*32+tl.arange(0,32)
    y=_block(P,S,M,B,ix*W,ix<L,MODE,32)
    tl.store(Out+ix[:,None]*32+tl.arange(0,32)[None,:],y,ix[:,None]<L)

class SameReduction(torch.nn.Module):
    def __init__(self,w,v):
        super().__init__()
        self.weight=w
        self.v=v
    def forward(self,x):
        n,k=self.weight.shape
        m=x.numel()//k
        bm=1 if m==1 and self.v!=2 else 16
        bn,bg=(4,16) if bm==1 else (16,4)
        out=torch.empty((*x.shape[:-1],n),device=x.device,dtype=x.dtype)
        _linear[(triton.cdiv(m,bm),triton.cdiv(n,bn))](x.contiguous(),self.weight,
            self.weight,self.weight,self.weight,out,m,n,k,6,0,bm,bn,bg)
        return out

@torch.inference_mode()
def run(key):
    a=key.endswith('Instruct')
    folder=Path('.local/initial')/key
    tok=AutoTokenizer.from_pretrained(folder/'nv',local_files_only=True)
    if a:
        t=[dict(role=r,content=c) for r,c in zip(['user','assistant']*2,['What is a tide?', 'A tide is a periodic rise and fall of the sea.', 'What causes it?', 'Gravity from the Moon and the Sun pulls on the oceans.'])]
        ids,ctx=render(tok,t).ids,prompt(tok,t[:-1])
    else:
        ids=tok.encode('By the time the morning tide reached the stone steps, the last boat had left the harbour. The old lighthouse keeper watched its sails disappear into the mist. A little later, the sun rose above the hills.',add_special_tokens=False)
        ctx=ids[:16]
    x=torch.as_tensor(ids,device='cuda')[None,:]
    test=torch.as_tensor(ctx,device='cuda')[None,:]
    def forward(model):
        y=model(x,use_cache=False).logits[0].float()
        cache=model(x[:,:-1],use_cache=True).past_key_values
        z=model(x[:,-1:],past_key_values=cache,use_cache=True).logits[0,-1].float()
        g=model.generate(test,attention_mask=torch.ones_like(test),do_sample=False,
                  max_new_tokens=8,pad_token_id=tok.eos_token_id,use_cache=True)[0,len(ctx):]
        return y,z,g.tolist()
    result=[]
    for mode in ('w2','w4','pair','nv'):
        dense=load(folder/mode,'decoded','cuda')
        packed=load(folder/mode,'triton','cuda')
        actual,inc,greedy=forward(dense)
        errors=[]
        total=0
        for name,layer in packed.named_modules():
            if not isinstance(layer,PackedLinear):continue
            ref=dense.get_submodule(name).weight
            out=torch.empty_like(ref)
            l=out.numel()//32
            _extract[(triton.cdiv(l,32),)](layer.payload,layer.steps,layer.mask,layer.book,out,l,layer.tag,layer.width)
            delta=(ref.float()-out.float()).abs()
            total+=out.numel()
            errors.append(torch.stack([(delta!=0).sum(),(delta>=1e-10).sum(),delta.max()]))
            parent,leaf=name.rsplit('.',1)
            setattr(dense.get_submodule(parent),leaf,SameReduction(ref,1))
        err=torch.stack(errors)
        for version in (1,2):
            for m in packed.modules():
                if isinstance(m,PackedLinear): m.version=version
            for m in dense.modules():
                if isinstance(m,SameReduction): m.v=version
            same,cache_s,g_s=forward(dense)
            pilot,cache_p,g_p=forward(packed)
            d=dict(mode=mode,version=version,total=total,differ=int(err[:,0].sum()),significant=int(err[:,1].sum()),
                   max_abs=float(err[:,2].max()),logit_delta=float((pilot-actual).norm()/actual.norm()),
                   same_reduction_delta=float((pilot-same).norm()/same.norm()),
                   same_reduction_kv_delta=float((cache_p-cache_s).norm()/cache_s.norm()),
                   kv_delta=float((pilot[-1]-cache_p).norm()/pilot[-1].norm()),
                   greedy_equal=g_p==greedy,same_reduction_greedy=g_p==g_s)
            print(d,flush=True)
            result.append(d)
        del dense,packed
        gc.collect()
    Path('results/diagnose-'+key+'.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': run(sys.argv[1])
