"""Development scoring with one resident transformer. Keep the same batches and BF16 classifier."""
from pathlib import Path
from types import SimpleNamespace
import gc,sys,time
import torch,numpy as np
from transformers import AutoModelForCausalLM,AutoTokenizer
from walshlm import dev,loader as model
from walshlm.queue import read,sha,atomic,ident
from walshlm.data import development
from walshlm.metrics import summarize

class Teacher:
    @torch.inference_mode()
    def __init__(self,src,records,device):
        clean=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                local_files_only=True).eval().to(device)
        self.states=[]
        self.device=device
        for batch in dev.grouped(records):
            x,valid=dev.batchify(records,batch,device)
            h=clean.model(input_ids=x[:,:,0],attention_mask=valid,use_cache=False).last_hidden_state
            self.states.append((x[:,:,0].cpu(),valid.cpu(),h.detach().cpu()))
        self.lm_head=clean.lm_head
        self.index=0
        del clean
        gc.collect()
        if device!='cpu':torch.cuda.empty_cache()
    def model(self,input_ids,attention_mask,use_cache):
        x,valid,h=self.states[self.index]
        self.index+=1
        if use_cache or not torch.equal(input_ids.cpu(),x) or not torch.equal(attention_mask.cpu(),valid):
            raise ValueError('batch differs from teacher')
        return SimpleNamespace(last_hidden_state=h.to(self.device))

@torch.inference_mode()
def score(key,root,device,fixture=False):
    src=Path('.local/models')/key
    chat=key.endswith('Instruct')
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    data=development(key)
    if fixture:data=data[:6]
    if device!='cpu':torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    teacher=Teacher(src,data,device)
    engine=model.load(root,'decoded',device)
    if not torch.equal(teacher.lm_head.weight,engine.lm_head.weight):raise ValueError('head')
    rows=dev.measure(engine,teacher,data,chat,device)
    if teacher.index!=len(teacher.states):raise ValueError('coverage')
    del teacher
    gc.collect()
    if device!='cpu':torch.cuda.empty_cache()
    total=summarize([r['stats'] for r in rows])
    domains={s:summarize([r['stats'] for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})}
    gen=dev.generated(engine,tok,device) if chat and not fixture else []
    scores={g:float(np.mean([r['success'] for r in gen if r['family']==g])) for g in sorted({r['family'] for r in gen})}
    rank=float(np.mean(list(scores.values()) if scores else [d['nll'] for d in domains.values()]))
    result=dict(key=key,method=root.name,split='development',backend='decoded',artifact=sha(root/'packed.safetensors'),
        code=sha(dev.__file__),offload_code=sha(__file__),loader_code=sha(model.__file__),data=sha(next((Path('.local/splits')/key).glob('dev-*.json'))),
        total=total,domains=domains,generated_scores=scores,primary=rank,items=rows,generation=gen,
        peak_allocated=torch.cuda.max_memory_allocated() if device!='cpu' else None,seconds=time.monotonic()-start)
    if fixture:
        clean=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                 local_files_only=True).eval().to(device)
        ref=dev.measure(engine,clean,data,chat,device)
        if rows!=ref:raise ValueError('offload changed metrics')
        return dict(checkpoint=key,records=len(rows),code=sha(__file__),scores=ident(rows),equal=True,device=device)
    return result

def run(key,modes,experiment='fitted'):
    if experiment!='fitted':raise ValueError('score fitted models only')
    for rid in modes:
        folder=Path('.local/fitted')/key/rid
        meta=read(folder/'walshlm.json')
        if meta['provenance']['run']!=rid or meta['provenance']['config']['key']!=key:raise ValueError('run')
        dest=Path('results/dev/fitted')/key/(rid+'.json')
        if dest.exists():
            old=read(dest)
            if (old['artifact']!=sha(folder/'packed.safetensors') or old['code']!=sha(dev.__file__) or
                old['data']!=sha(next((Path('.local/splits')/key).glob('dev-*.json')))):
                raise ValueError('stale result')
            continue
        result=score(key,folder,'cuda')
        print(key,rid,result['primary'],result['peak_allocated'],result['seconds'],flush=True)
        atomic(dest,result)
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    device=sys.argv[1]
    out=[]
    for suffix in ('','-Instruct'):
        key='SmolLM2-135M'+suffix
        out.append(score(key,Path('.local/initial')/key/'pair',device,True))
    print(out)
    atomic(Path('results')/('offload-fixture-'+device+'.json'),out)
