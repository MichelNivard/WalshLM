"""Independent large matched controls for full-moment local and sequential raw and post-norm anchors."""
import sys
from pathlib import Path
from scripts.stream import process

def anchors(key):
    if key not in ('SmolLM2-1.7B','SmolLM2-1.7B-Instruct'):raise ValueError(key)
    yield dict(mode='nv',a=1,b=1,mix=1.)
    yield dict(mode='nv',a=1,b=1,mix=0.)
    yield dict(mode='nv',a=1,b=0,mix=0.)
    if key.endswith('Instruct'):yield dict(mode='nv',a=1,b=1,mix=0.,prose=True)

if __name__=='__main__':
    jobs={k:list(anchors(k)) for k in sys.argv[1:]}
    for j in range(max(map(len,jobs.values()))):
        for key,work in jobs.items():
            if Path('.local/STOP').exists():raise SystemExit('stop requested')
            if j<len(work):process(key,'anchor',j,work[j])

