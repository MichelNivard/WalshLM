"""Exact multiple-choice knapsack over complete projection tensors, charging one mode byte per tensor."""
from pathlib import Path
import math,os
import numpy as np
from . import codec

MODES=('w2','pair','w4')

def optimize(costs,losses,capacity):
    if not costs or set(costs)!=set(losses):raise ValueError('missing costs')
    names=sorted(costs)
    # First reserve the smallest encoding of every tensor, including the mode tags.
    spent=sum(min(costs[k].values())+1 for k in names)
    unit=0
    for k in names:
        if set(costs[k])!=set(MODES) or set(losses[k])!=set(MODES):raise ValueError('mode set')
        for m,v in costs[k].items():
            if not isinstance(v,int) or v<1 or not np.isfinite(losses[k][m]):raise ValueError('input')
            unit=math.gcd(unit,v-min(costs[k].values()))
    unit=unit or 1
    n=(capacity-spent)//unit+1
    if n<=0:raise ValueError('infeasible')
    d=np.full(n,np.inf)
    d[0]=0
    trace=[]
    for k in names:
        new=np.full_like(d,np.inf)
        choices=np.full(n,-1,dtype='i1')
        base=min(costs[k].values())
        for j,m in enumerate(MODES):
            extra=(costs[k][m]-base)//unit
            if extra>=n:continue
            val=d[:n-extra]+losses[k][m]
            better=val<new[extra:]
            new[extra:][better]=val[better]
            choices[extra:][better]=j
        trace.append(choices)
        d=new
    i=int(d.argmin())
    optimum=d[i]
    if not np.isfinite(optimum):raise ValueError('no solution')
    total=spent+i*unit
    result={}
    for k,t in reversed(list(zip(names,trace,strict=True))):
        if t[i]<0:raise ValueError('invalid traceback')
        result[k]=m=MODES[t[i]]
        i-=(costs[k][m]-min(costs[k].values()))//unit
    if i or sum(1+costs[k][m] for k,m in result.items())!=total:raise ValueError('accounting')
    return result,total,float(optimum)

def write(path,decisions,fetch):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        for name,mode in sorted(decisions.items()):
            f.write(bytes([MODES.index(mode)]))
            f.write(fetch(name,mode))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return path.stat().st_size

def parse(path,shapes):
    with path.open('rb') as f:
        for k,(rows,cols) in sorted(shapes.items()):
            head=f.read(1)
            if not head or head[0]>=len(MODES):raise ValueError('mode tag')
            mode=MODES[head[0]]
            n=4+rows*((cols+31)//32)*codec.BLOCK_BYTES[mode]
            data=f.read(n)
            if len(data)!=n:raise ValueError('payload')
            yield k,mode,data
        if f.read(1):raise ValueError('excess bytes')
