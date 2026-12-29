"""Local MT-Bench pairwise variant. No model identifiers in the two orders of the judge prompts."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,hashlib,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from walshlm.queue import atomic,read,sha,ident
from . import auxiliary as a
from .freeze import gate,FROZEN
from .core_run import checkpointed,save_result
from .chat_run import panels,private,encode
from .inference import groups,decode

def verify_judge():
    cfg=read(Path('configs/judge.json'))
    folder=Path('.local/models')/cfg['id'].split('/')[-1]
    if cfg['id']!='Qwen/Qwen2.5-7B-Instruct':raise ValueError('judge')
    for f,(size,h) in cfg['files'].items():
        if Path(f).name!=f or (folder/f).stat().st_size!=size:raise ValueError('file')
        actual=sha(folder/f) if len(h)==64 else hashlib.sha1(f'blob {size}\0'.encode()+(folder/f).read_bytes()).hexdigest()
        if h!=actual:raise ValueError('judge digest')
    return folder,cfg

@torch.inference_mode()
def chunked(model,tok,batch,device,chunk=256):
    # Limit the attention workspace for long multi-turn answers. Keep positions before padding masked.
    lengths=[len(q['input']) for q in batch]
    n,m=len(batch),max(lengths)
    budget=batch[0]['budget']
    if any(q['budget']!=budget for q in batch):raise ValueError('nonuniform budget')
    pad=tok.pad_token_id
    eos=model.generation_config.eos_token_id
    if isinstance(eos,int):eos=[eos]
    ids=torch.full((n,m),pad,dtype=torch.long)
    mask=torch.zeros((n,m+budget),dtype=torch.long)
    for i,q in enumerate(batch):
        ids[i,-lengths[i]:]=torch.as_tensor(q['input'])
        mask[i,m-lengths[i]:]=1
    ids,mask=ids.to(device),mask.to(device)
    position=(mask.cumsum(-1)-1).clamp_min(0)
    cache=None
    stop=torch.as_tensor(eos,device=device)
    done=torch.zeros(n,device=device,dtype=torch.bool)
    output=[]
    for start in range(0,m,chunk):
        end=min(m,start+chunk)
        res=model.model(input_ids=ids[:,start:end],attention_mask=mask[:,:end],
            position_ids=position[:,start:end],past_key_values=cache,use_cache=True)
        cache=res.past_key_values
    for j in range(budget):
        top=model.lm_head(res.last_hidden_state[:,-1]).argmax(-1)
        output.append(top)
        done|=(top[:,None]==stop).any(-1)
        if j+1==budget or (j%8==7 and done.all()):break
        end=m+j+1
        res=model.model(input_ids=top[:,None],attention_mask=mask[:,:end],position_ids=position[:,end-1:end],
                        past_key_values=cache,use_cache=True)
        cache=res.past_key_values
    return [decode(tok,s,budget,[],eos) for s in torch.stack(output,1).tolist()]

def pairs(data,x,y,tok):
    items=[]
    for qid,cat,question,reference in data:
        for turn in (1,2):
            for flip in (False,True):
                left,right=(x,y) if not flip else (y,x)
                prompt=a.judge_prompt(question,reference,left[str(qid)],right[str(qid)],turn)
                code=f'{qid}-{turn}-{int(flip)}'
                items.append(encode(tok,code,prompt,a.CFG['judge_tokens'],32768))
    return items

def summarize(rows):
    by=defaultdict(list)
    for r in rows:
        turn='turn-'+str(r['turn'])
        for key in ('all',turn,r['category'],turn+'/'+r['category']):by[key].append(r)
    out={}
    for k,part in by.items():
        counts=Counter(r['outcome'] for r in part)
        valid=len(part)-counts['invalid']
        out[k]=dict(n=len(part),valid=valid,**{v:counts[v] for v in ('win','tie','loss','invalid')},
            reversals=sum(int(r['reversal'] or 0) for r in part),disagreement=sum(int(r['disagree'] or 0) for r in part),
            win_equivalent=(counts['win']+.5*counts['tie'])/valid if valid else None,
            invalid_verdicts=sum(v is None for r in part for v in r['votes']),
            truncated=sum(sum(r['truncated']) for r in part))
    return out

def compare(model,tok,folder,data,requests):
    results={}
    lengths=[len(r['input'])+r['budget'] for r in requests]
    for j,idx in enumerate(groups(lengths,16384,16)):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        batch=[requests[i] for i in idx]
        vals=checkpointed(lambda:chunked(model,tok,batch,'cuda'),folder/f'{j:04}.json',batch)
        for q,v in zip(batch,vals,strict=True):results[q['id']]=v
        print(j,len(results),len(requests),max(lengths[i] for i in idx),flush=True)
    records=[]
    for qid,cat,_,refs in data:
        for turn in (1,2):
            pair=[results[f'{qid}-{turn}-{k}'] for k in (0,1)]
            votes=[a.verdict(x['text']) for x in pair]
            records.append(dict(id=qid,category=cat,turn=turn,reference=bool(refs),votes=votes,
                 truncated=[v['truncated'] for v in pair],lengths=[v['length'] for v in pair],**a.reconcile(*votes)))
    return records

def run(key):
    if not key.endswith('-Instruct'):raise ValueError('chat only')
    _,_,freeze=gate(key,'bf16')
    d=read(Path('results/choices')/(key+'.json'))
    data=panels()[0]['mt']
    folder,cfg=verify_judge()
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,torch_dtype=torch.bfloat16,
                     attn_implementation='sdpa').to('cuda').eval()
    seen={}
    for label in ('4.5','3','2.5'):
        for other in dict.fromkeys(['bf16','original','matched',d['methods'][label]['match'],'strongest']):
            x,y=[private(key,k,freeze) for k in (label,other)]
            key_pair=(ident(x),ident(y))
            replies=[read(Path('results/chat')/key/v/'mt-greedy.json')['digest'] for v in (label,other)]
            spec=dict(answers=replies,key=key,method=label,control=other,freeze=freeze,input_hashes=list(key_pair),
                    config=sha('configs/chat-eval.json'),judge=cfg['revision'],code=sha(__file__),
                    inference=sha('evaluation/inference.py'),chunk=256,batch=16,budget=16384)
            path=Path('results/judge')/key/(label+'-vs-'+other+'.json')
            if key_pair in seen:records=seen[key_pair]
            else:
                work=Path('.local/judge')/key/ident(spec)
                records=compare(model,tok,work,data,pairs(data,x,y,tok))
                seen[key_pair]=records
            save_result(path,dict(spec=spec,items=records,summary=summarize(records)))
            print(label,other,summarize(records)['all'],flush=True)

if __name__=='__main__':run(*sys.argv[1:])
