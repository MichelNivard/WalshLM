"""Census of full-model representation choices, with no change to the development leaderboard."""
from pathlib import Path
from contextlib import ExitStack
import struct,sys,time,os
import numpy as np
import torch
from safetensors import safe_open
from walshlm import codec,page,wide,loader
from walshlm.queue import atomic,read,sha,ident

# Every group falls into one stratum according to the BF16 matrix, before fitting.
CUTS=[.5,1.,1.45,2.,4.,8.,16.]
LABELS=['original','matched','legacy','wide','page']
def tally(w,blobs,base):
    x=w.float().numpy().reshape(-1,32)
    energy=np.einsum('ij,ij->i',x,x,dtype='d')
    normal=energy.mean()
    band=np.searchsorted(np.square(CUTS)*normal,energy,side='right')
    width=codec.BLOCK_BYTES[base]
    piece=32*4096
    cols=['groups','energy','wide_extended','page_extended','both_extended','selector_bits']+LABELS
    stat=np.zeros((len(CUTS)+1,len(cols)),dtype='d')
    exponents=np.zeros((len(CUTS)+1,17),dtype=np.int64)
    for start in range(0,len(x),piece):
        y=x[start:start+piece]
        b=band[start:start+piece]
        if len(y)%32:raise ValueError('incomplete page')
        def payload(name):
            r=blobs[name]
            size=18 if name in ('original','matched') else width
            a=4+start*size
            return r[:4].tobytes()+r[a:a+len(y)*size].tobytes()
        raw=np.frombuffer(payload('wide'),'u1',offset=4).reshape(-1,width)
        wide_mask=wide.slots(raw[:,0].astype('i')+256*raw[:,1].astype('i'))>15
        _,exps,_=page.parse(base,payload('page'))
        dynamic=exps>0
        n=dynamic.sum(1)
        widths=page.WIDTH[n]
        if (widths.sum(1)+1+32*(n>0)+4*n!=512).any():raise ValueError('page overhead')
        identifiers=b*17+exps.ravel()
        exponents+=np.bincount(identifiers,minlength=exponents.size).reshape(exponents.shape)
        dynamic=dynamic.ravel()
        def add(i,v):stat[:,i]+=np.bincount(b,weights=v,minlength=len(CUTS)+1)
        for i,v in enumerate([np.ones(len(y)),energy[start:start+piece],wide_mask,dynamic,wide_mask&dynamic,widths.ravel()]):
            add(i,v)
        for i,(name,mode) in enumerate(zip(LABELS,['nv','nv',base,base+'-wide',base+'-page'],strict=True)):
            z=loader.decode(mode,payload(name)).reshape(-1,32)
            err=codec.as_float(codec.bf16(z))-y
            add(i+6,np.einsum('ij,ij->i',err,err,dtype='d'))
    if int(stat[:,0].sum())!=len(x) or exponents.sum()!=len(x):raise ValueError('group coverage')
    return dict(columns=cols,totals=stat.sum(0).tolist(),by_rms=stat.tolist(),exponents=exponents.tolist())

def job(key,record,old):
    mode=record['method'].split('-')[0]
    source=read(Path('results')/('source-'+key+'.json'))
    root=Path('.local/models')/key/'model.safetensors'
    targets={k:record['references'][k] for k in LABELS[:-1]}
    targets['page']=record['summary']
    paths={k:((Path('.local/initial')/key/'nv') if k=='original' else
           (Path('.local/fitted')/key/x['method']))/'packed.safetensors' for k,x in targets.items()}
    files={k:v['artifact'] for k,v in targets.items()}
    files['bf16']=source['sha256']['model.safetensors']
    cfg=dict(key=key,rate=mode,split='development',files=files,cuts=CUTS,
        code={f:sha(f) for f in ['scripts/range_census.py','walshlm/codec.py','walshlm/loader.py','walshlm/page.py','walshlm/wide.py']})
    path=Path('results')/('range-census-'+key+'-'+mode+'.json')
    if path.exists():
        if read(path)['spec']!=cfg:raise ValueError('audit version')
        return
    cache=Path('.local/range-census')/ident(cfg)
    sources=dict(paths,bf16=root)
    meta=read(paths['page'].parent/'walshlm.json')
    names=sorted(meta['projections'])
    if len(names)!=source['projections']:raise ValueError('matrix count')
    for k,f in sources.items():
        if sha(f)!=files[k]:raise ValueError('changed file '+k)
    out={}
    start=time.monotonic()
    with ExitStack() as stack:
        opened={k:stack.enter_context(safe_open(f,framework='pt',device='cpu')) for k,f in sources.items()}
        for i,name in enumerate(names):
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            dest=cache/(name+'.json')
            if not dest.exists():
                data=opened['bf16'].get_tensor(name)
                raw={k:opened[k].get_tensor(name).numpy().reshape(-1) for k in LABELS}
                if len({v[:4].tobytes() for k,v in raw.items() if k in ('legacy','wide','page')})!=1:
                    raise ValueError('gain changed')
                row=tally(data,raw,mode)
                atomic(dest,dict(spec=ident(cfg),row=row,hash=ident(row)))
            r=read(dest)
            if r['hash']!=ident(r['row']) or r['spec']!=ident(cfg):raise ValueError('corrupt census checkpoint')
            out[name]=r['row']
            if i%24==0:print(key,mode,i,len(names),flush=True)
    full={k:np.sum([x[k] for x in out.values()],0) for k in ['by_rms','exponents','totals']}
    s=full['totals']
    if (s[0]!=source['groups'] or s[2]!=old['ranges']['extended'] or
        s[3]!=record['ranges']['extended'] or s[5]!=record['ranges']['selector_bits']):
        raise ValueError('count differs from fit log')
    totals=dict(zip(out[names[0]]['columns'],s.tolist()))
    val=dict(spec=cfg,totals=totals,by_rms=full['by_rms'].tolist(),columns=out[names[0]]['columns'],
             exponents=full['exponents'].tolist(),matrices={k:v['totals'] for k,v in out.items()},
             definitions='Intervals left-closed by group RMS divided by matrix RMS. Energy and squared errors sum over weights. Counts refer to 32-weight groups. Both NVFP4 layouts use two adjacent 16-weight blocks.',
             controls={k:x['total'] for k,x in dict(targets,bf16=record['references']['bf16']).items()})
    atomic(path,val)
    print(key,mode,round(time.monotonic()-start,1),totals,flush=True)

def main(key):
    torch.set_num_threads(1)
    rows=read(Path('results')/('range-quality-'+key+'.json'))['rows']
    by={r['method']:r for r in rows}
    for r in rows:
        if r['method'].endswith('-page'):job(key,r,by[r['method'].replace('-page','-wide')])
if __name__=='__main__':
    for key in sys.argv[1:]:main(key)
