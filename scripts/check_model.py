"""Integration probe on new synthetic strings. No development or benchmark examples."""
import gc,json,os,sys,time
from pathlib import Path
import torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
from walshlm.model import load
from walshlm.metrics import score,summarize
from walshlm.chat import render,prompt

@torch.inference_mode()
def run(key,device):
    src=Path('.local/models')/key
    tokenizer=AutoTokenizer.from_pretrained(src,local_files_only=True)
    if 'Instruct' in key:
        t=[dict(role=r,content=c) for r,c in zip(['user','assistant']*2,['What is a tide?', 'A tide is a periodic rise and fall of the sea.', 'What causes it?', 'Gravity from the Moon and the Sun pulls on the oceans.'])]
        d=render(tokenizer,t)
        ids,mask,context=d.ids,d.assistant,prompt(tokenizer,t[:-1])
    else:
        text='By the time the morning tide reached the stone steps, the last boat had left the harbour. The old lighthouse keeper watched its sails disappear into the mist. A little later, the sun rose above the hills.'
        ids=tokenizer.encode(text,add_special_tokens=False)
        mask=[True]*len(ids)
        context=ids[:16]
    x=torch.as_tensor(ids,device=device)[None,:]
    test=torch.as_tensor(context,device=device)[None,:]
    y=torch.tensor(mask,dtype=torch.bool,device=device)
    teacher=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to(device)
    teacher_logits=teacher(x,use_cache=False).logits[0]
    trace=[]
    for mode in ('bf16','nv','seedlm','w4','pair','w2'):
        folder=Path('.local/initial')/key/mode
        for backend in (['source'] if mode=='bf16' else ['decoded'] if mode=='seedlm' else ['decoded','triton' if device=='cuda' else 'cpu-reference']):
            model=teacher if backend=='source' else load(folder,backend,device)
            output=model(x,use_cache=False).logits[0]
            prefix=model(x[:,:-1],use_cache=True)
            inc=model(x[:,-1:],past_key_values=prefix.past_key_values,use_cache=True).logits[0,-1]
            generated=model.generate(test,attention_mask=torch.ones_like(test),do_sample=False,
                  max_new_tokens=8,pad_token_id=tokenizer.eos_token_id,use_cache=True)[0,len(context):]
            if backend in ('source','decoded'):
                baseline=output.clone()
                gtokens=generated.tolist()
            assert torch.isfinite(output).all()
            gap=baseline.float().topk(2).values
            changed=baseline.argmax(-1)!=output.argmax(-1)
            row=dict(mode=mode,backend=backend,**summarize(score(output,teacher_logits,x[0],y)),
                     rel_delta=float((output-baseline).float().norm()/baseline.float().norm()),
                     flips=int(changed.sum()),large_margin_flips=int((changed&((gap[:,0]-gap[:,1])>.5)).sum()),
                     kv_rel_delta=float((inc-output[-1]).float().norm()/output[-1].float().norm()),
                     kv_same_top=bool(inc.argmax()==output[-1].argmax()),tokens=generated.tolist(),
                     same_greedy=generated.tolist()==gtokens)
            trace.append(row)
            print(mode,backend,row['rel_delta'],row['kv_rel_delta'],row['flips'],row['same_greedy'],flush=True)
            del model,prefix,output
            gc.collect()
    dest=Path('results')/f'probe-{key}-{device}.json'
    dest.write_text(json.dumps(dict(key=key,device=device,scope='synthetic-integration-only',rows=trace),indent=2)+'\n')

if __name__=='__main__': run(*sys.argv[1:])
