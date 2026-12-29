"""Profile one complete transformer layer before scheduling a full tiled search."""
from pathlib import Path
import numpy as np
import torch,time,sys,resource,shutil
from safetensors import safe_open
from walshlm.queue import launch,atomic,read,sha,ident
from walshlm.screen import screen

def config(key):
    weights=f'.local/models/{key}/model.safetensors'
    expected=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]['files']['model.safetensors'][1]
    if sha(weights)!=expected:raise ValueError('source signature')
    return dict(job='shortlist',checkpoint=key,weights=weights,left=256,groups=32768,keep=128,
                modes=['w4','pair','w2'],dependencies=[weights,'configs/inputs.json','walshlm/screen.py','walshlm/codec.py'])

@torch.inference_mode()
def profile(cfg):
    key=cfg['checkpoint']
    dest=Path('results')/('fullwidth-'+key+'.json')
    search=read(Path('results')/('search-'+key+'.json'))
    cfgid=ident(dict(cfg=cfg,script=sha(__file__),deps={p:sha(p) for p in cfg['dependencies']}))
    cache=Path('.local/fullwidth')/cfgid
    scope=[r for r in search if r['selectors']==16384]
    performance=[]
    props=torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith('gfx1100'):raise ValueError('device')
    with safe_open(cfg['weights'],framework='pt',device='cpu') as src:
        names=sorted(k for k in src.keys() if k.startswith('model.layers.0.') and k.endswith('_proj.weight'))
        assert len(names)==7
        for name in names:
            w=src.get_tensor(name).float()
            g=w.view(-1,32)
            rms=float(np.float32(w.double().square().mean().sqrt().item())) or 1.
            shards=[]
            for j in range(0,len(g),cfg['groups']):
                file=cache/(name+f'-{j}.json')
                if file.exists():
                    shards.append(read(file))
                    continue
                if Path('.local/STOP').exists():raise RuntimeError('stopped')
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start=time.perf_counter()
                x=g[j:j+cfg['groups']].cuda()
                result=screen(x,rms,cfg['modes'],l=cfg['left'],keep=cfg['keep'])
                ids={m:ids.short().cpu().contiguous() for m,(ids,err) in result.items()}
                err={m:float(e[:,0].double().sum()) for m,(_,e) in result.items()}
                torch.cuda.synchronize()
                rec=dict(start=j,groups=len(x),seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
                      rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sse=err,
                      ids_sha256={k:__import__('hashlib').sha256(v.numpy().tobytes()).hexdigest() for k,v in ids.items()})
                atomic(file,rec)
                shards.append(rec)
                del result,ids,x
            out=dict(matrix=name,shape=list(w.shape),groups=len(g),seconds=sum(s['seconds'] for s in shards),
                     peak=max(s['peak'] for s in shards),shards=shards)
            performance.append(out)
            print(name,len(g),round(out['seconds'],2),out['peak'],flush=True)
    total=sum(s['groups'] for s in performance)
    assert total==2097152
    data=dict(id=cfgid,checkpoint=key,device=props.name,groups=total,joint_seconds=sum(s['seconds'] for s in performance),
         peak=max(s['peak'] for s in performance),layers=performance,selectors=65536,keep=128,
         shared_device=True,quarter_regret=float(np.mean([r['regret'] for r in scope])),
         quarter_recall=float(np.mean([r['recall'] for r in scope])))
    atomic(dest,data)
    print(data['joint_seconds'],data['quarter_regret'],data['quarter_recall'],flush=True)
    return data

if __name__=='__main__':
    c=config(sys.argv[1])
    p=profile(c)
    if 'launch' in sys.argv:
        if p['peak']>5*2**30 or p['quarter_regret']<.02 or shutil.disk_usage('.').free<100*2**30:
            raise RuntimeError('reconsider capacity or selector policy')
        r=launch(c)
        print('exhaustive_search',r.path.name,flush=True)
        r.execute()
        r.verify(True)
        print(read(r.path/'complete.json')['result'],flush=True)
