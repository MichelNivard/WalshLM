"""Versioned replacement-filtered inputs. Use old prefixes only when byte identity was verified."""
from pathlib import Path
import numpy as np
from . import variants
from .queue import read,sha
from .data import split

def directory(key):return Path('.local/clean')/key

def load(key,name,extra=False):
    p=directory(key)/(name+'.npy')
    if not p.exists():
        if key.endswith('Instruct') and (name.startswith('cal-') or name=='extension'):
            audit=read(Path('results')/('clean-'+key+'.json'))
            if any(r['name']==name for r in audit['reports']):raise ValueError('missing filtered input')
        return list(variants.private(key,name)) if extra else split(key,name)
    meta=read(p.with_suffix('.json'))
    stats=meta['stats']
    if sha(p)!=stats['sha256'] or stats['key']!=key or stats['name']!=name:raise ValueError('wrong version')
    x=np.load(p,allow_pickle=False)
    out=[]
    i=0
    for r in meta['rows']:
        out.append((r,x[i:i+r['tokens']]))
        i+=r['tokens']
    if len(x)!=i:raise ValueError('count')
    return out

def files(key,seed,n):
    if not key.endswith('-Instruct'):return []
    stem='cal-'+('smol-smoltalk' if '135M' in key else 'smoltalk')+'-'+str(seed)
    reports=read(Path('results')/('clean-'+key+'.json'))['reports']
    use=[]
    for r in reports:
        if r['name']==stem and n>r['first_changed_offset']:use.append(r['name'])
        if r['name']=='extension' and n>262144:use.append('extension')
    return use

def samples(cfg):
    name=cfg['filtered'][0]
    key=cfg['key']
    n=8192*max(cfg['A'],cfg['B'])
    if cfg['prose'] or cfg['variant']!='default' or cfg['filtered']!=files(key,cfg['seed'],n):
        raise ValueError('filtered input mismatch')
    values=variants.take(load(key,name),min(n,262144))
    if n>262144:
        if cfg['seed']!=1729 or 'extension' not in cfg['filtered']:raise ValueError('missing extension')
        values+=variants.take(load(key,'extension',True),n-262144)
    return values

