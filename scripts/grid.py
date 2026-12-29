"""Resumable two-worker preregistered calibration grid. Each job also runs development scoring."""
import argparse,gc,json,sys,time,traceback,os
from pathlib import Path
import torch
from scripts.trial import plan,trial
from walshlm.queue import atomic,read,sha

def recipes(stage):
    cells=[(1,1),(16,16),(16,1),(1,16),(2,1),(4,1),(1,2),(1,4)]
    if stage=='cross':
        for a,b in cells:
            for mix in (0.,1.):
                for mode in ('nv','w2','pair','w4'):
                    yield dict(mode=mode,a=a,b=b,mix=mix)
    elif stage=='objective':
        for mode in ('nv','w2','pair','w4'):
            for metric in ('weight','diag','full'):
                yield dict(mode=mode,a=1,b=0,metric=metric)
            yield dict(mode=mode,a=1,b=1,mix=.5)
    elif stage=='chat':
        for mode in ('nv','w2','pair','w4'):
            for variant in [dict(prose=True),dict(weight='hybrid'),dict(weight='assistant'),dict(weight='hybrid',emphasis=True)]:
                yield dict(mode=mode,a=1,b=1,**variant)
    else: raise ValueError(stage)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('stage',choices=('cross','objective','chat'))
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int)
    args=p.parse_args()
    if args.stage=='chat' and not args.key.endswith('Instruct'):raise ValueError(args.key)
    folder=Path('.local/grid')/args.key/args.stage
    failures=[]
    jobs=list(recipes(args.stage))
    for j,c in enumerate(jobs):
        if j<args.start or args.stop is not None and j>=args.stop:continue
        if Path('.local/STOP').exists():raise SystemExit('stop requested')
        label=f'{args.stage}-{j:02}'
        start=time.time()
        print('BEGIN',label,c,start,flush=True)
        try:
            cfg=plan(args.key,**c)
            rid=trial(cfg)
            data=Path('results/dev/fitted')/args.key/(rid+'.json')
            result=read(data)
            atomic(folder/(label+'.json'),dict(id=rid,recipe=c,start=start,finish=time.time(),
                   result_sha=sha(data),primary=result['primary'],total=result['total']))
            print('DONE',label,rid,round(time.time()-start,1),flush=True)
        except Exception as exc:
            traceback.print_exc()
            failures.append((j,type(exc).__name__))
            if len(failures)>=2:break
        gc.collect()
        torch.cuda.empty_cache()
    if failures: raise SystemExit(failures)
if __name__=='__main__':main()
