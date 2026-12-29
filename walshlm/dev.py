"""Evaluate engineering and development runs. No access to final tasks or scores."""
import json,sys,time,math,os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from .data import development
from .queue import atomic,read,sha
from .chat import dev_cases,prompt
from .metrics import summarize
from .model import load

def grouped(records,limit=4096):
    batch=[]
    for i in sorted(range(len(records)),key=lambda i:len(records[i][1])):
        length=len(records[i][1])
        if batch and length*(len(batch)+1)>limit:
            yield batch
            batch=[]
        batch.append(i)
    if batch:yield batch

def batchify(data,batch,device):
    n=max(len(data[i][1]) for i in batch)
    x=np.zeros((len(batch),n,4),dtype='i')
    valid=np.zeros((len(batch),n),dtype='i')
    for j,i in enumerate(batch):
        a=data[i][1]
        x[j,:len(a)]=a
        valid[j,:len(a)]=1
    return (torch.as_tensor(x,device=device,dtype=torch.long),torch.as_tensor(valid,device=device,dtype=torch.long))

@torch.inference_mode()
def measure(model,teacher,records,chat,device):
    rows=[]
    for batch in grouped(records):
        x,valid=batchify(records,batch,device)
        args=dict(input_ids=x[:,:,0],attention_mask=valid,use_cache=False)
        h=model.model(**args).last_hidden_state
        ref=teacher.model(**args).last_hidden_state if teacher!=model else h
        for j,i in enumerate(batch):
            entry,a=records[i]
            n=len(a)
            counts=torch.zeros((4,4),device=device,dtype=torch.float64)
            for k in range(0,n-1,256):
                end=min(k+256,n-1)
                logits=model.lm_head(h[j,k:end]).float()
                winners=logits.argmax(-1)
                truth=x[j,k+1:end+1,0]
                oracle=teacher.lm_head(ref[j,k:end]).argmax(-1) if teacher!=model else winners
                loss=-logits.log_softmax(-1).gather(1,truth[:,None]).flatten()
                metrics=torch.stack((torch.ones_like(loss),loss,winners==oracle,winners==truth),1)
                mask=torch.cat((x[j,k+1:end+1,1:],valid[j,k+1:end+1,None]),1).float()
                counts+=(mask.T[:,:,None].double()*metrics[None,:,:].double()).sum(1)
            raw=counts.cpu().numpy()
            rows.append(dict(id=entry['origin'],source=entry['source'],stats=raw[0 if chat else 3].tolist(),
                             first=raw[1].tolist(),end=raw[2].tolist(),full=raw[3].tolist()))
    return rows

@torch.inference_mode()
def generated(model,tok,device):
    tasks=list(dev_cases())
    seq=[prompt(tok,t) for g,i,t,a in tasks]
    results=[]
    for start in range(0,len(tasks),24):
        part=seq[start:start+24]
        n=max(map(len,part))
        ids=torch.full((len(part),n),tok.pad_token_id,dtype=torch.long,device=device)
        mask=torch.zeros_like(ids)
        for j,v in enumerate(part):
            ids[j,-len(v):]=torch.tensor(v,device=device)
            mask[j,-len(v):]=1
        answers=model.generate(input_ids=ids,attention_mask=mask,pad_token_id=tok.pad_token_id,
                  eos_token_id=tok.eos_token_id,max_new_tokens=96,do_sample=False,use_cache=True)[:,n:].tolist()
        for j,ans in enumerate(answers):
            g,i,_,target=tasks[start+j]
            stop=tok.eos_token_id in ans
            if stop: ans=ans[:ans.index(tok.eos_token_id)]
            text=tok.decode(ans,skip_special_tokens=False).strip()
            results.append(dict(family=g,index=i,success=int(text==target),tokens=len(ans),stopped=stop))
    return results

def run(key,modes,experiment='initial'):
    device='cuda'
    chat=key.endswith('Instruct')
    src=Path('.local/models')/key
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    teacher=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
                     attn_implementation='sdpa',local_files_only=True).eval().to(device)
    data=development(key)
    out=Path('results/dev')/experiment/key
    for mode in modes:
        dest=out/(mode+'.json')
        source=src if mode=='bf16' else Path('.local')/experiment/key/mode
        meta=sha(source/('model.safetensors' if mode=='bf16' else 'packed.safetensors'))
        protocol=sha(Path(__file__))
        fingerprint=sha(next((Path('.local/splits')/key).glob('dev-*.json')))
        if dest.exists():
            prior=read(dest)
            if (prior['artifact'],prior['code'],prior['data'])!=(meta,protocol,fingerprint):raise ValueError('stale result')
            continue
        model=teacher if mode=='bf16' else load(source,'decoded',device)
        tic=time.perf_counter()
        rows=measure(model,teacher,data,chat,device)
        total=summarize([r['stats'] for r in rows])
        domains={s:summarize([r['stats'] for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})}
        print(mode,total,'teacher forcing seconds',time.perf_counter()-tic,flush=True)
        gen=generated(model,tok,device) if chat else []
        scores={g:float(np.mean([r['success'] for r in gen if r['family']==g])) for g in sorted({r['family'] for r in gen})}
        rank=float(np.mean(list(scores.values()) if chat else [a['nll'] for a in domains.values()]))
        print(mode,scores,'primary',rank,'total seconds',time.perf_counter()-tic,flush=True)
        atomic(dest,dict(key=key,method=mode,split='development',backend='decoded',artifact=meta,code=protocol,data=fingerprint,
                         total=total,domains=domains,generated_scores=scores,primary=rank,items=rows,
                         generation=gen,seconds=time.perf_counter()-tic))
        del model
if __name__=='__main__': run(sys.argv[1],sys.argv[2:] or ['bf16','nv','seedlm','w4','pair','w2'])
