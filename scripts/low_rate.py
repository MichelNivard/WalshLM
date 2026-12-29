"""Separate diagnostic on the frozen six-matrix development sample. No new student training."""
from pathlib import Path
import time,sys,hashlib
import numpy as np
import torch
from safetensors.torch import load_file
from safetensors import safe_open
from scripts.round1 import errors
from walshlm import fit,refine,loader,codec,page,residual
from walshlm.queue import atomic,read,sha,ident
from walshlm.selector_index import Reader

def high_rate(key,selected):
    if selected:
        run=read(Path('results/choices')/(key+'.json'))['methods']['4.5']['runs']['1729']
    else:run=read(Path('.local/grid')/key/'cross/cross-03.json')['id']
    folder=Path('.local/fitted')/key/run
    meta=read(folder/'walshlm.json')
    file=folder/'packed.safetensors'
    src=read(Path('results/dev/fitted')/key/(run+'.json'))
    if src['split']!='development' or meta['mode'].split('-')[0]!='w4' or src['artifact']!=sha(file):
        raise ValueError('high rate source')
    return file,meta['mode'],run

def selectors(blob,tag):
    if tag=='w4-page':return page.parse('w4',blob)[0].flatten()
    return np.frombuffer(blob,'u1',offset=4).reshape(-1,18)[:,:2].copy().view('<u2').ravel()

def lowlist(reader,name,subset,rows):
    parts=[reader.load(i)[reader.mode] for i,r in enumerate(reader.done) if r['name'].split('@')[0]==name]
    return torch.cat(parts).reshape(rows,-1,128)[subset].reshape(-1,128).long()&65535

@torch.inference_mode()
def run(key,selected):
    if key not in ('SmolLM2-135M','SmolLM2-135M-Instruct'):raise ValueError('small only')
    torch.set_num_threads(1)
    seed=4265
    rng=np.random.default_rng(seed)
    folder=Path('.local/features')/key
    feature,=folder.glob('*.safetensors')
    f=load_file(feature)
    idx=read(Path('results')/('selector-index-'+key+'.json'))['id']
    source=Path('.local/models')/key/'model.safetensors'
    first=read(Path('results')/('round1-'+key+'.json'))
    high,tag,rid=high_rate(key,selected)
    pin=dict(key=key,split='development',feature=sha(feature),search=idx,high_rate=rid,mode=tag,
        source=sha(source),seed=seed,selected=selected,implementation={k:sha(k) for k in [
        'scripts/low_rate.py','scripts/round1.py','walshlm/fit.py','walshlm/refine.py','walshlm/residual.py',
        'walshlm/page.py','walshlm/codec.py','walshlm/loader.py','walshlm/wide.py']})
    if pin['source']!=read(Path('results')/('source-'+key+'.json'))['sha256']['model.safetensors']:
        raise ValueError('source')
    if pin['feature']!=read(feature.with_suffix('.json'))['sha']:raise ValueError('features')
    cache=Path('.local/low-rate')/ident(pin)
    refs={m:read(Path('results/dev/initial')/key/(m+'.json'))['total'] for m in ['bf16','nv']}
    readers={m:Reader(idx,m) for m in ('pair','w2')}
    tab=fit.table('cpu')
    output=[]
    with safe_open(source,framework='pt',device='cpu') as src,safe_open(high,framework='pt',device='cpu') as top:
        for name in sorted(k[4:] for k in f if k.startswith('cal.')):
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            dest=cache/(name+'.json')
            full=src.get_tensor(name)
            subset=np.sort(rng.choice(len(full),size=32,replace=False))
            if dest.exists():
                a=read(dest)
                if ident(a['rows'])!=a['sha'] or a['pin']!=ident(pin):raise ValueError('cache')
                output.extend(a['rows'])
                continue
            h,dev=f['cal.'+name],f['dev.'+name]
            w=full[subset]
            blob=top.get_tensor(name).numpy().tobytes()
            prior=torch.from_numpy(loader.decode(tag,blob,full.shape)[subset]).float().bfloat16()
            masks=torch.tensor(selectors(blob,tag).reshape(len(full),-1)[subset].astype('i')).reshape(-1,1)
            scale=fit.matrix_scale(full,'w2')
            records=[]
            def add(mode,method,raw,y,seconds,choices):
                records.append(dict(name=name,mode=mode,method=method,seconds=seconds,choices=choices,
                    bytes=len(raw),payload=hashlib.sha256(raw).hexdigest(),**errors(w,y,h,dev)))
                return records[-1]
            def record(mode,method,p,seconds=0.,choices=1):
                raw=p.bytes()
                y=torch.from_numpy(codec.decode(mode,raw,w.shape)).float().bfloat16()
                torch.testing.assert_close(y,p.weight,rtol=0.,atol=1.e-10)
                return add(mode,method,raw,y,seconds,choices)
            for mode in ('nv','pair','w2'):
                candidates=lowlist(readers[mode],name,subset,len(full)) if mode!='nv' else None
                scale0=fit.matrix_scale(full,mode)
                starts={'direct':fit.initialize(w,mode,candidates,tab,scale0)}
                if mode!='nv':
                    starts['signs']=fit.initialize(w,mode,masks,tab,scale)
                    starts['cascade']=fit.initialize(prior,mode,masks,tab,scale)
                for case,p in starts.items():
                    record(mode,case,p)
                    grad=(p.weight.float()-w.float())@h
                    t=time.perf_counter()
                    a=refine.sweep(w,p,candidates,h,grad,tab,direction='nearest')
                    row=record(mode,case+'-sweep',a,time.perf_counter()-t,126 if mode=='nv' else 128)
                    if case=='direct':
                        check,=[r for r in first['records'] if r['name']==name and r['mode']==mode and
                            r['method']=='nearest' and r['choices']==row['choices']]
                        if abs(row['dev']-check['dev'])>1.e-7:raise ValueError('round 1 parity')
            if not selected:
                for bits in (8,16):
                    ids=np.tile(np.arange(256),(len(masks),1)) if bits==8 else candidates.numpy()
                    for corr in (False,True):
                        t=time.perf_counter()
                        raw=residual.encode(bits,w.float().numpy(),ids,scale,corr)
                        elapsed=time.perf_counter()-t
                        decoded=residual.decode(bits,raw,w.shape,corr)
                        if len(raw)!=4+len(masks)*(8+(1+int(corr))*bits//8):raise ValueError('width')
                        add('scalar-'+str(bits),'residual' if corr else 'none',raw,
                            torch.from_numpy(decoded).float().bfloat16(),elapsed,ids.shape[1])
            atomic(dest,dict(rows=records,pin=ident(pin),sha=ident(records)))
            print(key,name,len(records),flush=True)
            output.extend(records)
    means={}
    for mode,method in sorted(set((r['mode'],r['method']) for r in output)):
        group=[r for r in output if r['mode']==mode and r['method']==method]
        if len(group)!=6:raise ValueError('coverage')
        means[mode+' '+method]=dict(seconds=sum(r['seconds'] for r in group),
            **{metric:float(np.exp(np.log([r[metric] for r in group]).mean())) for metric in ('dev','cal','weight')})
    out=Path('results')/('low-rate-'+('selected-' if selected else 'pilot-')+key+'.json')
    atomic(out,dict(pin=pin,records=output,means=means,references=refs,
        metric='Relative squared projection error on 32 fixed rows. Token metrics apply only to whole models.'))
    print(key,{k:round(v['dev'],6) for k,v in means.items()},flush=True)

if __name__=='__main__':
    for key in ('SmolLM2-135M','SmolLM2-135M-Instruct'):run(key,'--selected' in sys.argv)
