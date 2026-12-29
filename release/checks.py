"""Produce offline BF16 teacher fixtures, run all local release checks, and publish rehearsal receipts."""
from pathlib import Path
import sys,os,gc
import torch
from .verify import make_teacher,CASES,replay
from .prepare import LARGE,title,directory,privacy
from .publish import ALL
from walshlm.queue import sha,read,atomic,ident

BACKENDS=('decoded','ggml-cpu','triton','ggml-hip')

def teacher():
    torch.set_num_threads(2)
    for k in LARGE:
        dest=Path('.local/golden')/(k+'.json')
        root=Path('.local/models')/k
        checksum=sha(root/'model.safetensors')
        if checksum!=read(Path('results')/('source-'+k+'.json'))['sha256']['model.safetensors']:
            raise ValueError('teacher source')
        if not dest.exists():make_teacher(k,root,dest)
        d=read(dest)
        if d['source']!=checksum or d['cases']!=ident(CASES) or d['key']!=k or len(d['rows'])!=6:
            raise ValueError('teacher fixture')
        print('teacher',k,sha(dest))

def validate(path,folder,backend):
    data=read(path)
    meta=read(folder/'walshlm.json')
    if (data['checksums']!=sha(folder/'SHA256SUMS') or data['key']!=meta['provenance']['key'] or
        data['backend']!=backend or data['script']!=sha('release/verify.py') or data['mode']!=meta['mode']):
        raise ValueError('package or loader changed')
    if len(data['cases'])!=6 or len(data['generated'])!=1+int(data['key'].endswith('Instruct')):
        raise ValueError('coverage')
    if backend=='ggml-hip' and data['buffers']!={'ROCm0':168}:raise ValueError('offload')
    if any(v['characters']<=0 for v in data['generated']):raise ValueError('empty answer')
    return data

def local(backend,exe=None):
    if backend not in BACKENDS:raise ValueError(backend)
    for key,r in ALL:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        dest=Path('results/local-reload')/title(key,r)/(backend+'.json')
        source=directory(key,r)
        if not dest.exists():replay(source,backend,dest,exe)
        validate(dest,source,backend)
        gc.collect()
        if backend=='triton':torch.cuda.empty_cache()

def rehearsal():
    for key in LARGE:
        prefix='Instruct' if key.endswith('Instruct') else 'Base'
        root=directory(key,'4.5',True)
        files=privacy(root)
        meta=read(root/'walshlm.json')
        if not meta['provenance']['draft']:raise ValueError('expected preflight')
        rows={}
        for backend in BACKENDS:
            p=Path('.local/rehearsal-probe')/(prefix+'-'+backend+'.json')
            rows[backend]=validate(p,root,backend)
        ref=rows['decoded']
        for k,r in rows.items():
            if [x['input'] for x in r['cases']]!=[x['input'] for x in ref['cases']]:raise ValueError('input changed')
            if r['generated'][0]['input']!=ref['generated'][0]['input']:raise ValueError('prompt changed')
        report=dict(split='authored smoke fixtures',key=key,draft=True,run=meta['provenance']['run'],
            inputs=ident(CASES),files=len(files),versions=rows,
            packed_bytes=(root/'packed.safetensors').stat().st_size,gguf_bytes=(root/'model.gguf').stat().st_size)
        dest=Path('results/rehearsal')/(key+'.json')
        if dest.exists() and read(dest)!=report:raise ValueError('keep superseded preflight')
        atomic(dest,report)
        print(key,ident(report))

if __name__=='__main__':
    if sys.argv[1]=='teacher':teacher()
    elif sys.argv[1]=='rehearsal':rehearsal()
    else:local(*sys.argv[1:])
