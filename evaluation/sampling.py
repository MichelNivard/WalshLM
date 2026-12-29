"""Independent random streams for the predefined sampled dialogue subset."""
import hashlib
import torch
from transformers import TemperatureLogitsWarper,TopPLogitsWarper
from evaluation.inference import groups,decode

def stream(seed,key,device):
    value=int(hashlib.sha256((str(seed)+'|'+str(key)).encode()).hexdigest()[:15],16)
    return torch.Generator(device=device).manual_seed(value)

def draw(scores,generators):
    adjusted=TemperatureLogitsWarper(.7)(None,scores.float())
    kept=TopPLogitsWarper(.9)(None,adjusted)
    probs=kept.softmax(dim=-1)
    return torch.cat([torch.multinomial(p[None,:],1,generator=g) for p,g in zip(probs,generators,strict=True)])

@torch.inference_mode()
def sample(engine,tok,requests,device,seed,batch_size=8):
    if not requests or not isinstance(seed,int) or batch_size<1:raise ValueError('sample inputs')
    budgets={r['budget'] for r in requests}
    if len(budgets)!=1 or len({r['id'] for r in requests})!=len(requests):raise ValueError('incompatible requests')
    budget=budgets.pop()
    lengths=[len(r['input']) for r in requests]
    if min(lengths)<1 or budget<1 or max(lengths)+budget>8192:raise ValueError('context')
    if tok.pad_token_id!=tok.eos_token_id or any(r.get('stops') for r in requests):
        raise ValueError('SmolLM2 dialogue only')
    eos=tok.eos_token_id
    results=[None]*len(requests)
    # Sorting by ID first also fixes the order of equal-length inputs.
    ordered=sorted(range(len(requests)),key=lambda i:str(requests[i]['id']))
    for block in groups([lengths[i] for i in ordered],8192,min(8,batch_size)):
        indices=[ordered[i] for i in block]
        b=len(indices)
        m=max(lengths[i] for i in indices)
        generators=[stream(seed,requests[i]['id'],device) for i in indices]
        ids=torch.full((b,m),eos,dtype=torch.long)
        mask=torch.zeros((b,m+budget),dtype=torch.long)
        for j,i in enumerate(indices):
            ids[j,-lengths[i]:]=torch.as_tensor(requests[i]['input'])
            mask[j,m-lengths[i]:]=1
        ids,mask=ids.to(device),mask.to(device)
        position=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
        past=None
        ended=torch.zeros(b,device=device,dtype=torch.bool)
        seq=[]
        for j in range(budget):
            end=m+j
            res=engine(input_ids=ids,past_key_values=past,attention_mask=mask[:,:end],
                       position_ids=position[:,end-ids.shape[1]:end],use_cache=True,logits_to_keep=1)
            past=res.past_key_values
            ids=draw(res.logits[:,-1],generators)
            seq.append(ids)
            ended|=ids[:,0]==eos
            if (j+1)%8==0 and ended.all():break
        for i,generated in zip(indices,torch.cat(seq,dim=1).tolist(),strict=True):
            results[i]=decode(tok,generated,budget,[],[eos])
    return results
