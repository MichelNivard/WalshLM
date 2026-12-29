"""Group four output shards per commit on congested storage. Kernel input tiles stay at 2,048."""
from pathlib import Path
import sys,hashlib,shutil
import torch
from safetensors import safe_open
from scripts.large_search import config,profile
from walshlm.screen import screen
from walshlm.queue import launch,atomic,read

@torch.inference_mode()
def run(key):
    cfg=config(key)
    p=profile(cfg)
    if p['peak']>5*2**30 or p['quarter_regret']<.02 or shutil.disk_usage('.').free<100*2**30:
        raise RuntimeError('revisit capacity')
    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
    sample=p['layers'][0]
    group=cfg['groups']
    cfg['groups']=group*4
    with safe_open(cfg['weights'],framework='pt',device='cpu') as src:
        w=src.get_tensor(sample['matrix']).float()
        gain=float(w.double().square().mean().sqrt().float())
        out=screen(w.view(-1,32)[:cfg['groups']].cuda(),gain,cfg['modes'],l=cfg['left'],keep=cfg['keep'])
        for m,(ids,values) in out.items():
            for j,s in enumerate(ids.split(group)):
                if hashlib.sha256(s.short().cpu().numpy().tobytes()).hexdigest()!=sample['shards'][j]['ids_sha256'][m]:
                    raise RuntimeError('selector ordering')
        peak=torch.cuda.max_memory_allocated()
        if peak>5*2**30:raise RuntimeError('revisit peak')
        print('coalesced tile check',peak,flush=True)
        del out,ids,values,s
        torch.cuda.empty_cache()
    job=launch(cfg)
    atomic(Path('results')/('coalesced-'+key+'.json'),dict(id=job.path.name,profile=p['id'],checked_groups=cfg['groups'],
           modes=cfg['modes'],peak=peak))
    print('exhaustive_search',job.path.name,flush=True)
    job.execute()
    job.verify(True)
    print(read(job.path/'complete.json')['result'],flush=True)

if __name__=='__main__':run(sys.argv[1])

