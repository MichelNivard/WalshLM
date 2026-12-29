"""Verify the sampled path against the original Transformers sampler on development prompts."""
from pathlib import Path
import sys,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from evaluation.sampling import sample,stream,draw
from evaluation.inference import generate
from walshlm.queue import atomic,ident,sha
from walshlm.chat import prompt,dev_cases

@torch.inference_mode()
def run(device):
    path=Path('.local/models/SmolLM2-135M-Instruct')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True,
        attn_implementation='sdpa').to(device).eval()
    req=[dict(input=prompt(tok,turns),id=f'fixture-{i}',budget=20,stops=[])
         for i,(_,_,turns,_) in enumerate(list(dev_cases())[::12])]
    report={}
    for seed in (1729,3253):
        streams=[stream(seed,r['id'],device) for r in req]
        separate=[stream(seed,r['id'],device) for r in req]
        for j in range(10):
            scores=torch.randn((len(req),49152),generator=stream(seed,j,device),device=device)
            z=draw(scores,streams)
            alone=torch.cat([draw(row[None,:],[g]) for row,g in zip(scores,separate,strict=True)])
            if not torch.equal(z,alone):raise ValueError('RNG depends on grouping')
        a=generate(model,tok,req,device,seed)
        b=sample(model,tok,req,device,seed,batch_size=1)
        if a!=b:raise ValueError(('single sequence mismatch',sum(r==s for r,s in zip(a,b))))
        c=sample(model,tok,req,device,seed)
        rev=sample(model,tok,req[::-1],device,seed)[::-1]
        if c!=rev:raise ValueError('order dependence')
        report[str(seed)]=dict(single_matches_transformers=len(a),stream_checks=10*len(a),batch_matches_reversed=len(c),
            batch_matches_single=sum(r==s for r,s in zip(b,c)),batch_digest=ident(c),single_digest=ident(b))
        print(device,seed,report[str(seed)],flush=True)
    out=dict(device=device,fixture='8 development prompts, 20 new tokens',result=report,
        files={p:sha(p) for p in ['evaluation/sampling.py','evaluation/inference.py','scripts/test_sampling.py']})
    atomic(Path('results')/('sampler-'+device+'.json'),out)

if __name__=='__main__':run(sys.argv[1])
