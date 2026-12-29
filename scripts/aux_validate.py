"""Verify the repeated context and extension draws against each seed's exact 32x prefix."""
from pathlib import Path
import sys
import numpy as np
from walshlm.queue import atomic,read,sha
from walshlm.auxfit import records,plan
from walshlm import guarded,variants
from scripts.recheck import plan as configure

def check(key):
    tests=[]
    for seed in (3253,5051):
        for kind in (['long','segmented','default'] if key.endswith('Instruct') else ['short','long','segmented','default']):
            extension=kind=='default'
            spec=configure(key,dict(a=64 if extension else 1,mode='nv',seed=seed,variant=kind))
            cfg=plan(spec)
            a=records(cfg)
            matrix=np.concatenate([x for _,x in a])
            if cfg['job']!='auxfit' or len(matrix)!=(524288 if extension else 8192):raise ValueError('budget')
            if extension:
                prefix=configure(key,dict(a=32,mode='nv',seed=seed))
                ex=guarded.samples(prefix) if prefix.get('filtered') else variants.samples(prefix)
                if not np.array_equal(matrix[:262144],np.concatenate([x for _,x in ex])):raise ValueError('prefix')
                if {r['origin'] for r,_ in a[len(ex):]} & {r['origin'] for r,_ in ex}:raise ValueError('overlap')
            if kind=='long':long=matrix
            if kind=='segmented' and (not np.array_equal(long,matrix) or max(len(x) for _,x in a)>1024):
                raise ValueError('segmentation')
            tests.append(dict(seed=seed,variant=kind,count=len(matrix),assistant=int(matrix[:,1].sum()),
                         longest=max(len(x) for _,x in a),parts=len(a)))
    result=dict(key=key,draws=tests,stats=sha('results/aux-draws-'+key+'.json'),code=sha('walshlm/auxfit.py'))
    atomic(Path('results')/('aux-validated-'+key+'.json'),result)
    print(key,len(tests),'validated',flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:check(key)
