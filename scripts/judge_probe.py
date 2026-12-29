"""Check the frozen local judge on authored controls only. Never use benchmark replies here."""
from pathlib import Path
import sys,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from evaluation import auxiliary as a,chat_run,judge,rewrite_review as rr
from walshlm.queue import atomic,read,sha,ident

PROBES=[
    (1,'math',['What is the sum of 17 and 24?','What is twice that sum?'],['41','82'],
     ['The sum is 41.','Twice the sum is 82.'],['The sum is 31.','Twice that sum is 52.']),
    (2,'writing',['Return exactly the word blue, without punctuation.',
                  'Now write the same word in uppercase. Return only that word.'],[],
     ['blue','BLUE'],['red','YELLOW']),
]

def requests(tok):
    data=[p[:4] for p in PROBES]
    ok={str(p[0]):p[4] for p in PROBES}
    wrong={str(p[0]):p[5] for p in PROBES}
    compare=judge.pairs(data,ok,wrong,tok)
    review=[]
    for i,(src,proposal,om,ad) in enumerate(rr.PROBES):
        item=dict(source=src,edit_request='Paraphrase while preserving every fact.',reference=src,proposal=proposal)
        review.append(chat_run.encode(tok,i,rr.messages(item),rr.BUDGET,32768))
    return compare,review

def analyze(compare,review,replies,checks):
    results={}
    for q,r in zip(compare,replies,strict=True):
        results[q['id']]=dict(vote=a.verdict(r['text']),truncated=r['truncated'],tokens=r['length'])
    pairs=[]
    for uid,*_ in PROBES:
        for turn in (1,2):
            votes=[results[f'{uid}-{turn}-{flip}'] for flip in (0,1)]
            pairs.append(dict(id=uid,turn=turn,orders=votes,**a.reconcile(*[v['vote'] for v in votes])))
    edits=[]
    for q,r in zip(review,checks,strict=True):
        src,proposal,om,ad=rr.PROBES[q['id']]
        outcome=rr.parse(r['text'],src,proposal)
        edits.append(dict(expected=[om,ad],actual=outcome,correct=outcome['valid'] and
            [outcome['omission'],outcome['addition']]==[om,ad],truncated=r['truncated']))
    return dict(pairs=pairs,edits=edits)

def run(check):
    folder,cfg=judge.verify_judge() if not check else (Path('.local/models/Qwen2.5-7B-Instruct'),None)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    compare,review=requests(tok)
    for batch in (compare,review):
        lengths=[len(q['input'])+q['budget'] for q in batch]
        if max(lengths)*len(batch)>16384:raise ValueError('input size')
        print('qa probe',len(batch),max(lengths),len(batch)*max(lengths),flush=True)
    if check:return
    if torch.cuda.device_count()!=1:raise ValueError('one discrete card required')
    spec=dict(judge=cfg['revision'],inputs=ident([compare,review]),code={p:sha(p) for p in
        ('scripts/judge_probe.py','evaluation/judge.py','evaluation/auxiliary.py',
         'evaluation/rewrite_review.py','evaluation/inference.py','configs/chat-eval.json')},
        torch=str(torch.__version__),chunk=256)
    folder_out=Path('.local/judge-probe')/ident(spec)
    dest=Path('results/judge-probe.json')
    if dest.exists():
        if read(dest)['spec']!=spec:raise ValueError('probe changed')
        return
    torch.cuda.reset_peak_memory_stats()
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,torch_dtype=torch.bfloat16,
                     attn_implementation='sdpa').to('cuda').eval()
    eos=model.generation_config.eos_token_id
    if set(eos)!={151643,151645}:raise ValueError('judge stop IDs')
    timings=[]
    outputs=[]
    for i,batch in enumerate([compare,review]):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        file=folder_out/f'{i}.json'
        if not file.exists():
            start=time.monotonic()
            items=judge.chunked(model,tok,batch,'cuda',chunk=256)
            atomic(file,dict(seconds=time.monotonic()-start,items=items,digest=ident(items),
                peak=torch.cuda.max_memory_allocated(),input_hash=ident(batch)))
        value=read(file)
        if value['input_hash']!=ident(batch) or value['digest']!=ident(value['items']):raise ValueError('probe receipt')
        outputs.append(value['items'])
        timings.append({k:v for k,v in value.items() if k!='items'})
    report=analyze(compare,review,*outputs)
    print('wins',sum(r['outcome']=='win' for r in report['pairs']),'of 4, edits',
          sum(r['correct'] for r in report['edits']),'of 4',flush=True)
    atomic(dest,dict(spec=spec,measurements=timings,**report))

if __name__=='__main__':run('--inputs' in sys.argv)

