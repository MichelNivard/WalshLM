"""Development only. Check complete models and layer offload before any timing runs."""
from collections import Counter
import gc,os,sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from walshlm.queue import read,sha,atomic,ident
from walshlm.data import development
from walshlm.loader import load
from walshlm.metrics import score,summarize
from .latency import TorchSession,Worker
from .check import compare

def files(key,tag):
    gguf=Path('.local/gguf')/(key+'-'+tag+'.gguf')
    if tag=='bf16':return gguf,Path('.local/models')/key
    if tag=='nv':return gguf,Path('.local/initial')/key/'nv'
    mode,kind=tag.split('-')
    j=('w4','pair','w2').index(mode)
    row=read(Path('.local/grid')/key/kind/f'{kind}-{j:03}.json')
    root=Path('.local/fitted')/key/row['id']
    meta=read(root/'walshlm.json')
    export=read(gguf.parent/'log'/(gguf.stem+'.json'))
    if (row['recipe']['mode']!=tag or export['sha256']!=sha(gguf) or not export['round_trip'] or
        export['projection_bytes']!=meta['projection_bytes']):raise ValueError('stale export')
    return gguf,root

def weights(log,depth,gpus):
    buffers=Counter(line.split()[-1] for line in log.read_text().splitlines() if line.startswith('walsh_weight '))
    if depth and sum(buffers.values())!=depth*7:raise ValueError(('missing layers',buffers))
    if depth and gpus and (any('CPU' in k for k in buffers) or len(buffers)!=gpus):
        raise ValueError(('verify GPU offload',buffers))
    return dict(buffers)

def test_session(engine,ids,mask,teacher,reference,batch):
    cases=[]
    for b in batch:
        tokens=np.stack([ids[i:i+96].numpy() for i in range(b)]).astype('<i4')
        whole=torch.tensor(engine.run(tokens,True,1))
        if whole.shape!=(b,96,49152) or not torch.isfinite(whole).all():raise ValueError('logits')
        engine.run(tokens[:,:-4],True,0)
        cache=torch.cat([torch.tensor(engine.run(tokens[:,j:j+1],False,2)) for j in range(92,96)],1)
        last=torch.tensor(engine.run(tokens,True,2))[:,0]
        final=torch.tensor(engine.run(tokens,True,0))
        if not torch.equal(final.long(),last.argmax(-1)):
            raise ValueError(('argmax protocol',final.tolist(),last.argmax(-1).tolist()))
        def quality(y):
            return summarize(score(y,teacher,ids[:96],mask[:96]))
        cases.append(dict(batch=b,last_only=compare(last,whole[:,-1]),drift=compare(whole[0],reference),metrics=quality(whole[0]),
            ref_metrics=quality(reference),cached=compare(cache.flatten(0,1),whole[:,-4:].flatten(0,1))))
    return cases

@torch.inference_mode()
def run(arch,key,tags):
    if arch not in ('hip','cpu','triton','hip-shard','triton-shard'):raise ValueError(arch)
    gpus=0 if arch=='cpu' else 1+int(arch.endswith('-shard'))
    if gpus!=0 and (len(os.environ['ROCR_VISIBLE_DEVICES'].split(','))!=gpus or
                    torch.cuda.device_count()!=gpus):raise ValueError('visibility')
    torch.set_num_threads(2)
    chat=key.endswith('Instruct')
    index,a=next((i,x[:99]) for i,(_,x) in enumerate(development(key)) if len(x)>=99 and
                 (not chat or x[:96,1].sum()>=24))
    ids=torch.from_numpy(a[:,0].copy()).long()
    mask=torch.from_numpy(a[:,1].copy()).bool() if chat else torch.ones_like(ids,dtype=torch.bool)
    def logits(m):return m(input_ids=ids[None,:96],use_cache=False).logits[0].float()
    base=AutoModelForCausalLM.from_pretrained(Path('.local/models')/key,local_files_only=True,
                      torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    teacher=logits(base)
    depth=base.config.num_hidden_layers
    del base
    for tag in tags:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        gguf,source=files(key,tag)
        digest=sha(source/('model.safetensors' if tag=='bf16' else 'packed.safetensors'))
        out=Path('results/qualification')/f'{arch}-{key}-{tag}.json'
        cfg=dict(arch=arch,key=key,tag=tag,artifact=digest,gguf=sha(gguf),dev_index=index,code={p:sha(p)
            for p in ['runtime/qualification.py','runtime/check.py','runtime/latency.py','runtime/worker.cpp',
                'runtime/client.py','runtime/decode.h','runtime/walsh-hip.h','runtime/walsh-cpu.h','walshlm/packed.py']})
        if out.exists() and read(out)['config']==cfg:continue
        reference=teacher if tag=='bf16' else logits(load(source,'decoded'))
        buffers={}
        if arch.startswith('triton'):
            engine=TorchSession(source,'bf16' if tag=='bf16' else 'triton',gpus==2)
            if tag!='bf16':
                buffers=dict(Counter(str(m.payload.device) for m in engine.engine.modules() if type(m).__name__=='PackedLinear'))
                if len(buffers)!=gpus or sum(buffers.values())!=depth*7:raise ValueError('placement')
        else:
            log=Path('.local/logs')/(out.stem+'.log')
            tree=Path(os.environ.get('LLAMA_BUILD','.local/range-'+arch.split('-')[0]))
            engine=Worker(tree/'bin',gguf,log,ngl=99 if gpus else 0,ctx=512,threads=2,seqs=4,verify=True)
        with engine:cases=test_session(engine,ids,mask,teacher,reference,[1,4])
        del engine
        if not arch.startswith('triton'):buffers=weights(log,0 if tag=='bf16' else depth,gpus)
        gc.collect()
        if gpus:torch.cuda.empty_cache()
        atomic(out,dict(config=cfg,buffers=buffers,cases=cases))
        print(arch,key,tag,buffers,[(round(r['drift']['relative_rms'],5),r['drift']['margin_over_half'],
            round(r['cached']['relative_rms'],5)) for r in cases],flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
