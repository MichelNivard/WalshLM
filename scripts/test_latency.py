"""Private development fixtures for exact-length, full-context and cached timing paths."""
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from runtime.latency import prompts,run,LENGTHS,BATCHES,TorchSession,Worker
from walshlm.queue import atomic,sha

def test():
    checked=[]
    for size in ('135M','1.7B'):
        for chat in [False,True]:
            key='SmolLM2-'+size+('-Instruct' if chat else '')
            src=Path('.local/models')/key
            t=AutoTokenizer.from_pretrained(src,local_files_only=True)
            for batch in BATCHES:
                for n in LENGTHS:
                    ids=prompts(t,chat,n,batch)
                    if len(set(map(tuple,ids)))!=len(ids) or ids.min()<0 or ids.max()>=49152:raise ValueError('prompt')
            if size=='1.7B':continue
            log=Path('.local/logs')/('test-latency-'+key+'.log')
            for backend in ('torch','ggml'):
                with (TorchSession(src,'cpu-bf16') if backend=='torch' else Worker('.local/build-cpu/bin',
                      Path('.local/gguf')/(key+'-bf16.gguf'),log,ctx=512,seqs=4,threads=2)) as engine:
                    for b in BATCHES:
                        ids=prompts(t,chat,32,b)
                        r=run(engine,ids,5)
                        if len(r['step_ms'])!=4 or min(r['step_ms'])<=0:raise ValueError('latency')
                        whole=engine.run(ids,True,2)[:,0]
                        engine.run(ids[:,:-1],True,0)
                        last=engine.run(ids[:,-1:],False,2)[:,0]
                        err=float(np.linalg.norm(whole-last)/np.linalg.norm(whole))
                        if err>.05:raise ValueError(('cache error',err))
                        checked.append(dict(input=r['input_sha256'],output=r['output_sha256'],model=key,
                                  batch=b,engine=backend,cache_error=err,steps=5))
                        print(key,backend,b,err,flush=True)
    atomic(Path('results/latency-fixture.json'),dict(checked=checked,code={p:sha(p) for p in
           ['scripts/test_latency.py','runtime/client.py','runtime/latency.py','runtime/worker.cpp']}))
if __name__=='__main__':test()
