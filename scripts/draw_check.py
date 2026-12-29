"""Confirm the unusually large raw 2.5-bit calibration interaction on independent draws."""
from pathlib import Path
import sys
from itertools import product
from scripts.recheck import process
from scripts.trajectory import panel
from walshlm.queue import atomic,read,sha
from walshlm.ranking import effect

KEY='SmolLM2-135M'
SEEDS=[1729,3253,5051]
MODES=['nv','w2']

def experiment():
    root=Path('results/dev/fitted')/KEY
    init=Path('results/dev/initial')/KEY
    scores=panel(KEY)
    output=dict(orientation='Positive is better mean development NLL',seeds=SEEDS,rows=[],
                controls={k:read(init/(k+'.json'))['total'] for k in ('bf16','nv')})
    for j,(mix,mode) in enumerate(product([0.,1.],MODES)):
        rows=[]
        for i,seed in enumerate(SEEDS):
            tests=[]
            for h,(a,b) in enumerate([(1,1),(16,1),(1,16)]):
                if Path('.local/STOP').exists():return
                if i==0:record=scores[mode,mix,a,b]
                else:
                    recipe=dict(a=a,b=b,mix=mix,mode=mode,seed=seed)
                    rid=process(KEY,'drawcheck',6*j+3*(i-1)+h,recipe)
                    record=read(root/(rid+'.json'))
                tests.append(record)
            rows.append(dict(seed=seed,records=[dict(run=r['method'],quality=r['total']) for r in tests],
                            A=effect([(1,tests[1]),(-1,tests[0])]),B=effect([(1,tests[2]),(-1,tests[0])])))
        output['rows'].append(dict(mode=mode,mix=mix,draws=rows))
    atomic(Path('results/draw-check.json'),output)
if __name__=='__main__':experiment()
