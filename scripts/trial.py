"""Resolve a recipe from pinned weights and calibration artifacts, and run it or resume."""
import argparse,sys
from pathlib import Path
from walshlm.queue import launch,read,sha,Run
from walshlm.dev import run as score

def plan(key,mode,a=1,b=1,mix=0.,seed=1729,weight='uniform',depth=None,metric='full',
         keep=128,passes=1,prose=False,emphasis=False,damp=0.,shrink=0.):
    src=Path('.local/models')/key
    split=key.replace('-Instruct','') if prose else key
    inp=next((Path('.local/splits')/split).glob(f'cal-*-{seed}.json'))
    files=['walshlm/'+s+'.py' for s in ['fit','codec','data','chat','model']]
    files+=['configs/inputs.json',str(inp),str(inp.with_suffix('.npy')),str(src/'config.json'),str(src/'model.safetensors')]
    pins=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]
    if sha(src/'model.safetensors')!=pins['files']['model.safetensors'][1]:raise ValueError('bad source model')
    cfg=dict(job='train',key=key,source=str(src),mode=mode,A=a,B=b,mix=mix,seed=seed,
             weighting=weight,keep=keep,passes=passes,metric=metric,dependencies=files,
             prose=prose,emphasis=emphasis,damp=damp,shrink=shrink,revision=pins['sha'])
    if depth:cfg['layers']=depth
    if mode!='nv':
        ids=[]
        for path in Path('.local/runs').glob('*/complete.json'):
            spec=read(path.parent/'spec.json')['config']
            if spec['job']=='shortlist' and spec['checkpoint']==key and spec['left']==256 and spec['keep']==128:
                ids.append(path.parent.name)
        if len(ids)!=1:raise RuntimeError('expected one verified search')
        cfg['shortlist']=ids[0]
        files.append(f'.local/runs/{ids[0]}/complete.json')
    return cfg

def trial(cfg):
    r=launch(cfg)
    print('run',r.path.name,cfg['key'],cfg['mode'],cfg['A'],cfg['B'],cfg['mix'],flush=True)
    r.execute()
    r.verify(True)
    output=Path('.local/fitted')/cfg['key']/r.path.name
    if output.exists():
        score(cfg['key'],[r.path.name],experiment='fitted')
    return r.path.name

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('mode',choices=['w4','w2','pair','nv'])
    for k,value,t in [('a',1,int),('b',1,int),('mix',0.,float),('seed',1729,int),('weight','uniform',str),
                      ('depth',None,int),('metric','full',str),('keep',128,int),('passes',1,int),
                      ('damp',0.,float),('shrink',0.,float)]:
        p.add_argument('--'+k,default=value,type=t)
    p.add_argument('--prose',action='store_true')
    p.add_argument('--emphasis',action='store_true')
    trial(plan(**vars(p.parse_args())))
