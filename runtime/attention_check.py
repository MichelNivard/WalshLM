"""Exercise ROCm SDPA on synthetic SmolLM2 layouts before choosing a deployment attention backend."""
import os,math
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from walshlm.queue import atomic,read,sha
from runtime.measure import idle,stop

def shapes():
    for q,k in ((9,3),(32,32)):
        for b in (1,4):
            for n in (32,512,2048,4096):
                yield q,k,b,n,False
                yield q,k,b,n+127,True

def reference(q,k,v,cache):
    # Bound the independent oracle's score matrix by evaluating a few query rows at a time.
    n=q.shape[2]
    h=q.shape[1]
    rep=h//k.shape[1]
    k=k.float().repeat_interleave(rep,1)
    v=v.float().repeat_interleave(rep,1)
    columns=torch.arange(k.shape[2],device=q.device)
    ys=[]
    for i in range(0,n,128):
        part=q[:,:,i:i+128].float()
        score=part@k.transpose(-1,-2)/math.sqrt(part.shape[-1])
        if not cache:
            rows=torch.arange(i,i+part.shape[-2],device=q.device)
            score.masked_fill_(columns[None,:]>rows[:,None],-math.inf)
        ys.append(score.softmax(-1)@v)
    return torch.cat(ys,2)

def trial(heads,keys,b,n,cache,device):
    def operand(h,length):
        return torch.randn(b,length,h,64,device=device).bfloat16().transpose(1,2)
    q=operand(heads,1 if cache else n)
    k,v=operand(keys,n),operand(keys,n)
    row=dict(heads=heads,keys=keys,batch=b,context=n,incremental=cache)
    args=dict(is_causal=not cache,enable_gqa=heads!=keys)
    impl=torch._fused_sdp_choice(q,k,v,**args)
    row['sdpa_choice']=int(impl)
    score_bytes=b*heads*n*q.shape[-2]*4
    row['fp32_scores']=score_bytes
    if impl==int(torch.nn.attention.SDPBackend.MATH.value) and 2*score_bytes>12*2**30:
        return dict(row,skipped='FP32 scores and their softmax alone exceed 12 GiB')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial=torch.cuda.memory_allocated()
    y=sdpa(q,k,v,**args)
    torch.cuda.synchronize()
    row['additional_bytes']=torch.cuda.max_memory_allocated()-initial
    z=reference(q,k,v,cache)
    err=(y.float()-z).square().mean().sqrt()/z.square().mean().sqrt()
    row['relative_rms']=float(err)
    if not row['relative_rms']<=.01:raise ValueError(('attention error',row))
    return row

@torch.inference_mode()
def run():
    setting=os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL','0')
    if setting not in ('0','1') or torch.cuda.device_count()!=1 or not torch.version.hip:
        raise ValueError('single ROCm device')
    torch.manual_seed(26877)
    spec=dict(code=sha(__file__),seed=26877,torch=str(torch.__version__),experimental=setting,
        gpu=torch.cuda.get_device_properties(0).gcnArchName)
    out=Path('results')/('sdpa-probe-'+setting+'.json')
    if out.exists():
        r=read(out)
        if r['spec']!=spec or len(r['rows'])!=32:raise ValueError('probe changed')
        return
    idle()
    rows=[]
    for args in shapes():
        stop()
        r=trial(*args,device='cuda')
        print(r,flush=True)
        rows.append(r)
        torch.cuda.empty_cache()
    atomic(out,dict(spec=spec,rows=rows))

if __name__=='__main__':run()

