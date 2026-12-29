"""Common BF16 and NVFP4 references for the six authored release checks."""
from pathlib import Path
import gc,sys
import torch
from walshlm.queue import atomic,read,sha,ident
from walshlm.metrics import score,summarize
from walshlm.loader import load
from release.verify import inputs,tokenizer,token_hash,CASES,TorchSession
from evaluation.freeze import KEYS,FROZEN,gate
from scripts.audit_public import require

@torch.inference_mode()
def measure(folder,source,tok,chat,teacher):
    rows=[]
    if source:engine=TorchSession(folder,'cpu-bf16')
    else:engine=load(folder,'decoded','cpu')
    for (x,m),item in zip(inputs(tok,chat),teacher['rows'],strict=True):
        require(token_hash(x,m)==item['input'],'prompt')
        if source:
            y=torch.tensor(engine.run(x[None,:],True,1)[0])
            require(y.argmax(-1).tolist()==item['top'],'teacher changed')
        else:
            y=engine(input_ids=torch.tensor(x[None,:],dtype=torch.long),use_cache=True,logits_to_keep=0).logits[0].float()
        logits=torch.zeros_like(y)
        logits[torch.arange(len(x)),item['top']]=1.
        v=score(y,logits,torch.tensor(x,dtype=torch.long),torch.tensor(m))
        rows.append(dict(input=item['input'],stats=v.tolist(),top=ident(y.argmax(-1).tolist())))
    return dict(cases=rows,total=summarize([x['stats'] for x in rows]))

def run(key,preflight):
    if key not in KEYS[-2:]:raise ValueError(key)
    torch.set_num_threads(2)
    src=Path('.local/models')/key
    tok=tokenizer(src)
    raw=Path('.local/golden')/(key+'.json')
    teacher=read(raw)
    require(teacher['source']==read(Path('results')/('source-'+key+'.json'))['sha256']['model.safetensors']
        and teacher['cases']==ident(CASES) and teacher['key']==key,'teacher')
    labels=['bf16','original']
    if not preflight:
        labels+=sorted(k for k in read(FROZEN)['boards'][key]['methods'] if k.startswith('matched') or k=='strongest')
    cache={}
    controls={}
    for label in labels:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        source=label=='bf16'
        file='model.safetensors' if source else 'packed.safetensors'
        if preflight:
            folder=src if source else Path('.local/initial')/key/'nv'
            expected=teacher['source'] if source else read(Path('results/dev/initial')/key/'nv.json')['artifact']
            require(sha(folder/file)==expected,'source weights')
        else:
            folder,meta,freeze=gate(key,label)
            expected=meta['hashes'][file]
            require(source or meta['mode']=='nv','wrong reference')
        if expected not in cache:
            cache[expected]=measure(folder,source,tok,key.endswith('Instruct'),teacher)
            gc.collect()
        controls[label]=dict(artifact=expected,**cache[expected])
        print(key,label,controls[label]['total'],flush=True)
    tag='fixture-preflight' if preflight else 'fixture'
    out=Path('results')/tag/(key+'.json')
    record=dict(key=key,inputs=ident(CASES),teacher=sha(raw),script=sha(__file__),methods=controls,
                freeze=None if preflight else freeze,backend='CPU BF16',torch=str(torch.__version__))
    if out.exists():require(read(out)==record,'changed control')
    else:atomic(out,record)

if __name__=='__main__':
    for key in KEYS[-2:]:run(key,'--preflight' in sys.argv)
