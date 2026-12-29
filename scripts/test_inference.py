"""Check repeated prefixes, ragged prompts, role boundaries and seeded generation without any final items."""
from pathlib import Path
import numpy as np
import torch,sys
from transformers import AutoModelForCausalLM,AutoTokenizer
from evaluation.inference import likelihoods,generate,decode
from evaluation.core import pair
from walshlm.queue import atomic,ident,sha
from walshlm.chat import prompt,dev_cases

@torch.inference_mode()
def check(device):
    key='SmolLM2-135M-Instruct'
    path=Path('.local/models')/key
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                                           attn_implementation='sdpa').to(device).eval()
    text=['The new route turned','Next station  ','Read the label and reply with a letter.\nAnswer:']
    options=[[' left',' right',' to the north',' around twice'],['bay','ridge','harbor'],['A','B','C','D']]
    cases=[dict(choices=[pair(tok,s,x) for x in opt]) for s,opt in zip(text,options,strict=True)]
    res=likelihoods(m,cases,device)
    single=likelihoods(m,cases,device,limit=1)
    baseline=[]
    for case in cases:
        out=[]
        for ids,n,trim in case['choices']:
            x=torch.tensor(ids,device=device)[None,:]
            logits=m(x[:,:-1],use_cache=False).logits[0,-n:].float()
            ll=logits.log_softmax(-1).gather(1,x[0,-n:,None]).double().sum()
            out.append(float(ll))
        baseline.append(out)
    isolated=max(float(np.abs(np.subtract(r,b)).max()) for r,b in zip(single,baseline,strict=True))
    if isolated>1e-6:raise ValueError(('single sequence drift',isolated))
    top=sum(int(np.argmax(r)==np.argmax(b)) for r,b in zip(res,baseline,strict=True))
    drift=max(float(np.abs(np.subtract(r,b)).max()) for r,b in zip(res,baseline,strict=True))
    ids=[prompt(tok,turns) for kind,i,turns,target in list(dev_cases())[::32]]
    rec=[dict(id=str(j),input=x,budget=6+j,stops=[]) for j,x in enumerate(ids)]
    ans=generate(m,tok,rec,device)
    assert len(ans)==3 and all(a['length']<=r['budget'] for r,a in zip(rec,ans))
    rev=generate(m,tok,rec[::-1],device,seed=1729)[::-1]
    direct=generate(m,tok,rec,device,seed=1729)
    assert rev==direct
    check=tok.encode('blue Question: test',add_special_tokens=False)
    assert decode(tok,check,len(check),['Question','Question:'],[tok.eos_token_id])['text']=='blue '
    assert top==len(cases)
    return dict(device=device,fixture='inference mechanics',choice_sets=len(cases),choices=sum(map(len,options)),
        same_argmax=top,max_ll_drift=drift,single_ll_drift=isolated,deterministic_lengths=[r['length'] for r in ans],
        seed_invariant_to_order=rev==direct,source=sha('evaluation/inference.py'))
if __name__=='__main__':
    r=check(sys.argv[1])
    print(r)
    atomic(Path('results/inference-check-'+sys.argv[1]+'.json'),r)
