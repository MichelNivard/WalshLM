"""ROCm backend for the independent LightEval-compatible prompt runner. One shared forward per identical prefix."""
from collections import defaultdict
import hashlib,math
import numpy as np
import torch
from transformers import GenerationConfig

def groups(lengths,limit,batch_size):
    batch=[]
    for i in sorted(range(len(lengths)),key=lengths.__getitem__):
        n=lengths[i]
        if batch and ((len(batch)+1)*n>limit or len(batch)>=batch_size):
            yield batch
            batch=[]
        batch.append(i)
    if batch:yield batch

@torch.inference_mode()
def likelihoods(engine,records,device,limit=4096):
    """Deduplicate identical token prefixes. Each continuation has its own teacher-forced suffix."""
    table=defaultdict(list)
    result=[]
    for i,r in enumerate(records):
        result.append([None]*len(r['choices']))
        for k,(ids,n,_) in enumerate(r['choices']):
            if n<=0 or n>=len(ids):raise ValueError('continuation length')
            table[tuple(ids[:-1])].append((i,k,ids[-n:]))
    seq=list(table)
    lengths=list(map(len,seq))
    for batch in groups(lengths,limit,128):
        m=max(lengths[i] for i in batch)
        tokens=torch.zeros((len(batch),m),dtype=torch.long)
        valid=torch.zeros_like(tokens)
        for ii,i in enumerate(batch):
            n=lengths[i]
            tokens[ii,:n]=torch.tensor(seq[i])
            valid[ii,:n]=1
        if hasattr(engine,'model'):
            h=engine.model(input_ids=tokens.to(device),attention_mask=valid.to(device),use_cache=False).last_hidden_state
        else:h=torch.from_numpy(engine.run(tokens.numpy(),op=1).copy()).to(device)
        out=[]
        rows=[]
        offsets=[]
        targets=[]
        for ii,i in enumerate(batch):
            end=lengths[i]
            spans=table[seq[i]]
            num=max(len(truth) for _,_,truth in spans)
            first=len(rows)
            rows.extend(range(ii*m+end-num,ii*m+end))
            for ix,k,truth in spans:
                out.append((ix,k,len(targets),len(truth)))
                offsets.extend(range(first+num-len(truth),first+num))
                targets.extend(truth)
        hidden=h.flatten(0,1).index_select(0,torch.tensor(rows,device=device))
        # Avoid creating logits for all instruction or question tokens.
        offset=torch.tensor(offsets,device=device)
        truth=torch.tensor(targets,device=device)
        scores=torch.empty(len(targets),device=device)
        for start in range(0,len(hidden),512):
            z=hidden[start:start+512]
            logits=engine.lm_head(z) if hasattr(engine,'model') else z
            take=(offset>=start)&(offset<start+len(z))
            scores[take]=logits.float().log_softmax(-1)[offset[take]-start,truth[take]]
        values=scores.double().cpu().numpy()
        if not np.isfinite(values).all():raise ValueError('nonfinite likelihood')
        for ix,k,start,n in out:result[ix][k]=float(values[start:start+n].sum(dtype='d'))
    if any(v is None for r in result for v in r):raise ValueError('incomplete scores')
    return result

def decode(tok,tokens,budget,stops,eos):
    seq=tokens[:budget]
    why='limit'
    for j,i in enumerate(seq):
        if i in eos:
            seq=seq[:j]
            why='eos'
            break
    text=tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    found=[(text.find(s),s) for s in stops if s in text]
    if found:
        at,s=min(found)
        text=text[:at]
        why='stop'
        # Record the number of generated tokens up to and including the stop string.
        for j in range(len(seq)):
            if s in tok.decode(seq[:j+1],skip_special_tokens=False,clean_up_tokenization_spaces=False):
                seq=seq[:j+1]
                break
    return dict(text=text,ids=seq,reason=why,empty=not text.strip(),length=len(seq),
                truncated=why=='limit',digest=hashlib.sha256(text.encode()).hexdigest())

@torch.inference_mode()
def generate(engine,tok,records,device,seed=None,batch_size=16,limit=8192,kv_limit=24576,eos=None):
    if eos is None:eos=[tok.eos_token_id]
    pad=tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    if seed is not None:batch_size=1
    lengths=[len(x['input']) for x in records]
    if any(n<1 for n in lengths):raise ValueError('empty prompt')
    outputs=[None]*len(records)
    for indices in groups(lengths,limit,batch_size):
        todo=indices.copy()
        while todo:
            count=len(todo)
            while count>1:
                group=todo[:count]
                cost=(max(lengths[i] for i in group)+max(records[i]['budget'] for i in group))*count
                if cost<=kv_limit:break
                count//=2
            group,todo=todo[:count],todo[count:]
            m=max(lengths[i] for i in group)
            budget=max(records[i]['budget'] for i in group)
            if budget<=0:raise ValueError('nonpositive budget')
            ids=torch.full((count,m),pad,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for k,i in enumerate(group):
                ids[k,-lengths[i]:]=torch.tensor(records[i]['input'])
                mask[k,-lengths[i]:]=1
            sampled=seed is not None
            if sampled:
                # A deterministic independent stream for each item. Batch order cannot affect the samples.
                key=str(seed)+'|'+str(records[group[0]]['id'])
                torch.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:15],16))
            config=dict(max_new_tokens=budget,use_cache=True,do_sample=sampled,num_beams=1,eos_token_id=eos,
                pad_token_id=pad,bos_token_id=tok.bos_token_id,repetition_penalty=1.)
            if sampled:config.update(temperature=.7,top_p=.9,top_k=0)
            if hasattr(engine,'generate'):
                res=engine.generate(input_ids=ids.to(device),attention_mask=mask.to(device),
                                    generation_config=GenerationConfig(**config))[:,m:].tolist()
            else:
                if count!=1 or sampled:raise ValueError('ggml quality probe requires greedy batch one')
                picked=[]
                nxt=engine.run(ids.numpy(),reset=True,op=0)
                for pos in range(budget):
                    picked.append(int(nxt[0]))
                    if picked[-1] in eos or pos+1==budget:break
                    nxt=engine.run(np.array([picked[-1]]),reset=False,op=0)
                res=[picked]
            for i,seq in zip(group,res,strict=True):
                x=records[i]
                outputs[i]=decode(tok,seq,x['budget'],x.get('stops',[]),eos)
    return outputs

