"""Compare math and flash SDPA on authored reload cases before long-context deployment runs."""
import gc,os,sys,contextlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from release.verify import inputs,tokenizer,token_hash,generation
from runtime.latency import TorchSession,prompts
from runtime.check import compare
from evaluation.freeze import KEYS,RATES
from walshlm.queue import sha,ident,read,atomic
from walshlm.metrics import score,summarize

def designs(key):
    source=Path('.local/models')/key
    yield 'bf16',source,'bf16',read(Path('results')/('source-'+key+'.json'))['sha256']['model.safetensors']
    yield 'original',Path('.local/initial')/key/'nv','triton',read(Path('results/dev/initial')/key/'nv.json')['artifact']
    d=read(Path('results/choices')/(key+'.json'))
    labels=list(dict.fromkeys([d['methods'][r]['match'] for r in RATES]+list(RATES)))
    for label in labels:
        run=d['methods'][label]['runs']['1729']
        yield label,Path('.local/fitted')/key/run,'triton',read(Path('results/dev/fitted')/key/(run+'.json'))['artifact']

def trial(engine,tok,chat,items,teacher,key,label):
    # Force each implementation. A missing flash kernel should fail here.
    outputs={}
    rows=[]
    for mode in ('math','flash'):
        selected=SDPBackend.MATH if mode=='math' else SDPBackend.FLASH_ATTENTION
        with sdpa_kernel([selected]):
            logits=[torch.tensor(engine.run(ids[None,:],True,1)[0]) for ids,mask in items]
            if any(not x.isfinite().all() for x in logits):raise ValueError('nonfinite logits')
            if label=='bf16' and mode=='math':teacher=logits
            scores=[score(x,t,torch.tensor(ids,dtype=torch.long),torch.tensor(mask)) for x,t,(ids,mask)
                    in zip(logits,teacher,items,strict=True)]
            with open(os.devnull,'w') as silent,contextlib.redirect_stdout(silent):
                replies=generation(engine,tok,chat)
            outputs[mode]=dict(total=summarize(scores),turns=replies)
            if mode=='math':ref=logits
            else:
                for x,y,(ids,mask) in zip(logits,ref,items,strict=True):
                    rows.append(dict(input=token_hash(ids,mask),**compare(x,y)))
    same=[a['sha256']==b['sha256'] for a,b in zip(outputs['math']['turns'],outputs['flash']['turns'],strict=True)]
    long=None
    if label=='bf16':
        ids=prompts(tok,chat,4096,4)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            first=engine.run(ids,True,0)
            last=engine.run(first[:,None],False,2)
            if last.shape!=(4,1,49152) or not np.isfinite(last).all():raise ValueError('cache')
        long=dict(batch=4,context=4096,first=ident(first.tolist()),second=ident(last.argmax(-1).tolist()),
                  allocated=torch.cuda.max_memory_allocated())
    print(key,label,'same generated turns',same,'logit flags',sum(r['flag'] for r in rows),flush=True)
    return dict(comparisons=rows,outputs=outputs,same_reply=same,long=long),teacher

def run(key):
    if key not in KEYS or torch.cuda.device_count()!=1:raise ValueError('one study GPU')
    if os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')!='1':raise ValueError('enable ROCm attention')
    chat=key.endswith('Instruct')
    tok=tokenizer(Path('.local/models')/key)
    items=list(inputs(tok,chat))
    spec=dict(key=key,code={p:sha(p) for p in ['runtime/attention_models.py','runtime/check.py',
        'runtime/latency.py','release/verify.py','walshlm/packed.py','walshlm/tiles.py']},
        torch=str(torch.__version__),decision=sha(Path('results/choices')/(key+'.json')),
        teacher='BF16 math attention',kernel=3,inputs=[token_hash(*item) for item in items])
    dest=Path('results')/('attention-models-'+key+'.json')
    if dest.exists():
        if read(dest)['spec']!=spec:raise ValueError('changed settings')
        return
    teacher=None
    rows={}
    for label,folder,backend,h in designs(key):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        if h!=sha(folder/('model.safetensors' if label=='bf16' else 'packed.safetensors')):
            raise ValueError('source weights')
        cache=Path('.local/attention')/ident(spec)/(label+'.json')
        if label!='bf16' and cache.exists():
            row=read(cache)
            if row['artifact']!=h:raise ValueError('wrong bytes')
        else:
            with TorchSession(folder,backend,version=3) as engine:
                row,teacher=trial(engine,tok,chat,items,teacher,key,label)
                row.update(artifact=h)
            del engine
            gc.collect()
            torch.cuda.empty_cache()
            atomic(cache,row)
        rows[label]=row
    atomic(dest,dict(spec=spec,rows=rows))

if __name__=='__main__':
    for name in sys.argv[1:] or KEYS:run(name)
