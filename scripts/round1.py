"""Frozen teacher-screen panels on representative attention and MLP rows."""
import sys,time,os
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
from safetensors import safe_open
import torch
from scripts.feature_cache import prepare
from walshlm import fit,refine,codec
from walshlm.queue import Run,atomic,read,sha,ident

def errors(w,hat,h,dev):
    e=hat.float()-w.float()
    def rel(a):
        return float(((e@a)*e).double().sum()/((w.float()@a)*w.float()).double().sum())
    return dict(weight=float(e.double().square().sum()/w.double().square().sum()),cal=rel(h),dev=rel(dev))

def get_search(key):
    runs=[]
    for p in Path('.local/runs').glob('*/complete.json'):
        spec=read(p.parent/'spec.json')['config']
        if spec['job']=='shortlist' and spec['checkpoint']==key and spec['keep']==128 and spec['left']==256:
            runs.append(p.parent)
    if len(runs)!=1:raise ValueError(runs)
    r=Run(runs[0])
    r.verify(True)
    return r

@torch.inference_mode()
def run(key):
    feature=prepare(key)
    torch.set_num_threads(1)
    f=load_file(feature)
    search=get_search(key)
    source=Path('.local/models')/key/'model.safetensors'
    spec=dict(features=sha(feature),search=search.path.name,model=sha(source),seed=4265,rows=32,
              code={str(p):sha(p) for p in (Path(__file__).relative_to(Path.cwd()),Path('walshlm/refine.py'),
                      Path('walshlm/fit.py'),Path('walshlm/codec.py'))})
    root=Path('.local/round1')/key/ident(spec)
    tab=fit.table('cpu')
    rng=np.random.default_rng(spec['seed'])
    records=[]
    with safe_open(source,framework='pt',device='cpu') as src:
        for name in sorted(k[4:] for k in f if k.startswith('cal.')):
            h,dev=f['cal.'+name],f['dev.'+name]
            weight=src.get_tensor(name)
            subset=np.sort(rng.choice(len(weight),size=spec['rows'],replace=False))
            w=weight[subset]
            shards=[search.load(s['index']) for s in search.done if s['name'].split('@')[0]==name]
            for mode in ('nv','w2','pair','w4','d4','d4x'):
                dst=root/(name+'-'+mode+'.json')
                if dst.exists():
                    records.extend(read(dst))
                    continue
                scale=fit.matrix_scale(weight,mode)
                choices=None
                if mode=='d4x':
                    choices=((torch.arange(256)*157+53)&255)[None,:].expand(w.numel()//32,-1)
                elif mode!='nv':
                    choices=torch.cat([s['w2' if mode=='d4' else mode] for s in shards]).reshape(
                               len(weight),-1,128)[subset].reshape(-1,128)
                old=refine.start(w,mode,choices,tab,scale)
                block=[]
                def record(method,p,seconds,k):
                    blob=p.bytes()
                    restored=torch.from_numpy(codec.decode(mode,blob,w.shape)).float().bfloat16()
                    torch.testing.assert_close(restored,p.weight,rtol=0.,atol=1.e-10)
                    row=dict(name=name,mode=mode,method=method,choices=k,seconds=seconds,bytes=len(blob),
                             **errors(w,restored,h,dev))
                    block.append(row)
                    return row
                record('initial',old,0.,1)
                variants=[('nearest',128),('nearest',32),('diagonal',32),('conditional',32),('alternate',32),
                          ('conditional',128),('reverse-feedback',128)]
                if mode in ('d4','d4x'):variants=[('nearest',32),('conditional',32)]
                if mode=='nv':variants=[(s,126) for s,k in variants if s!='nearest' or k==128]
                nearest=None
                seen=set()
                for method,k in variants:
                    if (method,k) in seen:continue
                    seen.add((method,k))
                    rev=method=='reverse-feedback'
                    inp=nearest if rev else old
                    g=(inp.weight.float()-w.float())@h
                    ids=choices[:,:k] if mode!='nv' else None
                    begin=time.perf_counter()
                    p=refine.sweep(w,inp,ids,h,g,tab,direction='feedback' if rev else method,reverse=rev)
                    elapsed=time.perf_counter()-begin
                    row=record(method,p,elapsed,k)
                    if method=='nearest' and nearest is None:nearest=p
                    base=errors(w,inp.weight,h,dev)['cal']
                    if row['cal']>base*1.00001:raise ValueError('quadratic increase')
                atomic(dst,block)
                records.extend(block)
                best=min(block,key=lambda r:r['dev'])
                print(key,name,mode,best['method'],best['choices'],round(best['dev'],6),flush=True)
    atomic(Path('results')/('round1-'+key+'.json'),dict(spec=spec,records=records))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
