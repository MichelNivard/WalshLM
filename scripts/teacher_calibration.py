"""Greedy BF16 continuations on training prompts only. Never publish generated text or tokens."""
from pathlib import Path
from collections import Counter
import sys,os,time
import torch,numpy as np
from transformers import AutoModelForCausalLM,AutoTokenizer
from scripts.chat_data import source_data
from scripts.more_data import protect_existing,save
from walshlm.queue import sha,read,atomic,ident
from walshlm.split import rows,stable
from walshlm.chat import prompt,render
from walshlm.data import calibration

@torch.inference_mode()
def run(key):
    if not key.endswith('-Instruct'):raise ValueError('chat only')
    src=Path('.local/models')/key
    rev=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]
    if sha(src/'model.safetensors')!=rev['files']['model.safetensors'][1]:raise ValueError('bad source model')
    tokenizer=AutoTokenizer.from_pretrained(src,local_files_only=True)
    records=calibration(key,1729,131072)
    source='HuggingFaceTB/'+('smol-smoltalk' if '135M' in key else 'smoltalk')
    required={r['row']:r for r,a in records}
    items={}
    for i,r in enumerate(rows(source_data(source,'train'))):
        if i not in required:continue
        turns=r['messages']
        if stable('\n'.join(m['content'] for m in turns))!=required[i]['sha']:raise ValueError('record mismatch')
        start=next(j for j,m in enumerate(turns) if m['role']=='assistant')
        items[i]=turns[:start]
        if len(items)==len(required):break
    prompts=[]
    for r,a in records:
        i=r['row']
        pos=np.flatnonzero(a[:,2])
        if not len(pos):continue
        turns=items[i]
        ids=prompt(tokenizer,turns)
        if not np.array_equal(a[:pos[0],0],ids):raise ValueError('generation prefix mismatch')
        if len(ids)>768:continue
        prompts.append((r,turns,ids))
    cfg=dict(teacher=rev['sha'],script=sha(__file__),seed=1729,cap=192,batch=16,decode='greedy',
            ids=ident([r['sha'] for r,_,_ in prompts]),torch=str(torch.__version__))
    root=Path('.local/teacher-cal')/key/ident(cfg)
    index,_,_=protect_existing(key)
    model=AutoModelForCausalLM.from_pretrained(src,local_files_only=True,attn_implementation='sdpa',
                                                torch_dtype=torch.bfloat16).eval().to('cuda')
    kept=[]
    reject=Counter()
    n=0
    stops=0
    for start in range(0,len(prompts),cfg['batch']):
        group=prompts[start:start+cfg['batch']]
        dest=root/f'b{start:05}.json'
        if not dest.exists():
            width=max(len(a) for _,_,a in group)
            x=torch.full((len(group),width),tokenizer.pad_token_id,dtype=torch.long,device='cuda')
            mask=torch.zeros_like(x)
            for j,(_,_,v) in enumerate(group):
                x[j,-len(v):]=torch.tensor(v,device='cuda')
                mask[j,-len(v):]=1
            out=model.generate(input_ids=x,attention_mask=mask,pad_token_id=tokenizer.pad_token_id,
                  eos_token_id=tokenizer.eos_token_id,max_new_tokens=cfg['cap'],use_cache=True,do_sample=False)
            payload=out[:,width:].tolist()
            atomic(dest,dict(ids=payload,sha=ident(payload)))
        cached=read(dest)
        if cached['sha']!=ident(cached['ids']):raise ValueError('bad batch')
        for (r,turns,v),response in zip(group,cached['ids'],strict=True):
            stopped=tokenizer.eos_token_id in response
            if stopped:response=response[:response.index(tokenizer.eos_token_id)]
            text=tokenizer.decode(response,skip_special_tokens=False)
            if not text.strip():
                reject['empty']+=1
                continue
            reason=index.reason([m['content'] for m in turns]+[text])
            if reason:
                reject[reason]+=1
                continue
            try:d=render(tokenizer,turns+[dict(role='assistant',content=text)])
            except ValueError:
                reject['template']+=1
                continue
            if not np.array_equal(d.ids[d.assistant],response):
                reject['changed_tokens']+=1
                continue
            a=np.stack([d.ids,d.assistant,d.starts,d.ends],1).astype('i')
            if not stopped:a=a[:len(v)+len(response)]
            if not np.array_equal(a[:len(v),0],v):raise ValueError('prefix changed')
            n+=len(a)
            stops+=stopped
            kept.append((dict(r,tokens=len(a),turns=1,assistant=len(response),response=stable(text),stopped=stopped),a))
            if n>=8192:break
        print('batch',start,'accepted',len(kept),'tokens',n,'rejections',dict(reject),flush=True)
        if n>=8192:break
    if n<8192:raise ValueError('insufficient responses')
    stats=save(key,'continuations',kept,reject)
    atomic(Path('results')/('teacher-calibration-'+key+'.json'),dict(config=cfg,stats=stats,stops=stops))
if __name__=='__main__':run(sys.argv[1])
