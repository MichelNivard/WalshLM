"""Create independent pre-calibration controls from verified search runs."""
import json,sys,time
from pathlib import Path
import torch,numpy as np
from walshlm import codec
from walshlm.queue import Run,read,sha
from walshlm.model import export

def locate(key,job):
    eligible=[]
    for p in Path('.local/runs').glob('*/complete.json'):
        r=Run(p.parent)
        if r.cfg.get('checkpoint')==key and r.cfg['job']==job:
            eligible.append(r)
    if len(eligible)!=1: raise RuntimeError(f'expected unique completed {key} {job}')
    r=eligible[0]
    r.verify(True)
    return r

def build(key,modes):
    src=Path('.local/models')/key
    pins=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]
    assert sha(src/'model.safetensors')==pins['files']['model.safetensors'][1]
    for mode in modes:
        start=time.perf_counter()
        job={'nv':None,'seedlm':'seedlm'}.get(mode,'shortlist')
        run=locate(key,job) if job else None
        evidence=dict(key=key,revision=pins['sha'],recipe='precalibration',mode=mode,
                      run=run.path.name if run else None,codec=sha('walshlm/codec.py'))
        out=Path('.local/initial')/key/mode
        if out.exists():
            meta=read(out/'walshlm.json')
            assert meta['provenance']==evidence
            assert all(sha(out/path)==h for path,h in meta['sha256'].items())
            continue
        def projection(k,v):
            if mode=='nv': return codec.encode('nv',v.float().numpy())
            shards=[m for m in run.done if m['name'].split('@')[0]==k]
            assert shards
            if mode=='seedlm':
                blob=b''.join(run.load(m['index'])['words'].numpy().tobytes() for m in shards)
                assert len(blob)==v.numel()//2
                return blob
            idx=np.concatenate([run.load(m['index'])[mode][:,0].numpy().astype('u2') for m in shards])
            return codec.encode(mode,v.float().numpy(),idx,shards[0]['metrics']['rms'])
        meta=export(src,out,mode,projection,evidence)
        print(key,mode,meta['projection_bytes'],meta['file_bytes'],round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':build(sys.argv[1],sys.argv[2:] or ['seedlm','nv','w2','w4','pair'])
