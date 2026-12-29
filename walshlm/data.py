"""Access prepared token data only via checked split names and hashes."""
from pathlib import Path
import numpy as np
from .queue import read,sha

def split(key,name,locked=False):
    if name.startswith('test-') and not locked: raise PermissionError('evaluation manifest required')
    root=Path('.local/splits')/key
    meta=read(root/(name+'.json'))
    data=root/(name+'.npy')
    if sha(data)!=meta['stats']['sha256']: raise ValueError('bad split hash')
    x=np.load(data,allow_pickle=False,mmap_mode='r')
    records=[]
    start=0
    for row in meta['rows']:
        end=start+row['tokens']
        records.append((row,np.array(x[start:end])))
        start=end
    if len(x)!=start: raise ValueError('incomplete index')
    return records

def development(key):
    if key.endswith('Instruct'):
        name='smol-smoltalk' if '135M' in key else 'smoltalk'
        return split(key,'dev-'+name+'-9377')
    return split(key,'dev-base-9377')

def calibration(key,seed,n,prose=False):
    if key.endswith('Instruct') and not prose:
        name='smol-smoltalk' if '135M' in key else 'smoltalk'
    else:
        key=key.replace('-Instruct','')
        name='base'
    records=split(key,f'cal-{name}-{seed}')
    out=[]
    for row,a in records:
        a=a[:n]
        out.append((row,a))
        n-=len(a)
        if n==0:break
    if n: raise ValueError('insufficient data')
    return out
