"""Generate and count conventional baselines with the pinned local quantizer."""
from pathlib import Path
import collections,subprocess,sys,time,os
from walshlm.queue import atomic,read,sha,ident
from runtime.adapt import UPSTREAM

ROOT=Path('.local/gguf')
TREE=Path('.local/src/llama.cpp')
EXE=Path('.local/build-cpu/bin/llama-quantize')
TYPES=('Q2_K','Q3_K_M','Q4_K_M')
IQ=('IQ2_S','IQ3_XXS','IQ4_NL')

def inspect(path,key):
    sys.path.insert(0,str(TREE/'gguf-py'))
    import gguf
    r=gguf.GGUFReader(path)
    src=read(Path('results')/('source-'+key+'.json'))
    all_count=all_size=count=size=0
    types=collections.Counter()
    other={}
    for t in r.tensors:
        n,b=int(t.n_elements),int(t.n_bytes)
        all_count+=n
        all_size+=b
        if t.name.startswith('blk.') and len(t.shape)>=2 and t.shape[1]>1:
            count+=n
            size+=b
            types[t.tensor_type.name]+=1
        else:other[t.name]=[t.tensor_type.name,n,b]
    if (count!=src['weights'] or sum(types.values())!=src['projections'] or
        'token_embd.weight' not in other or 'output.weight' in other):raise ValueError('tensor coverage')
    nbytes=path.stat().st_size
    return dict(sha256=sha(path),projection_bytes=size,projection_bpw=size*8/count,
        projection_types=dict(types),other=other,unique=all_count,tensor_bytes=all_size,
        file_bytes=nbytes,container_bytes=nbytes-all_size,whole_bpw=8*nbytes/all_count)

def run(key,types):
    source=ROOT/(key+'-bf16.gguf')
    if subprocess.check_output(['git','-C',TREE,'rev-parse','HEAD'],text=True).strip()!=UPSTREAM:
        raise ValueError('unexpected upstream')
    original=inspect(source,key)
    if original['projection_types']!={'BF16':read(Path('results')/('source-'+key+'.json'))['projections']}:
        raise ValueError('not the BF16 template')
    exe=sha(EXE)
    for mode in types:
        if Path('.local/STOP').exists():return
        if mode not in TYPES+IQ:raise ValueError(mode)
        out=ROOT/(key+'-'+mode+'.gguf')
        report=Path('results')/('gguf-'+key+'-'+mode+'.json')
        args=[]
        imp=None
        if mode in IQ:
            f=ROOT/(key+'.imatrix')
            imp=sha(f)
            args=['--imatrix',str(f),'--token-embedding-type','bf16']
        spec=dict(key=key,type=mode,upstream=UPSTREAM,exe=exe,source=original['sha256'],importance=imp,
                  threads=2,embedding='bf16' if mode in IQ else 'default')
        if report.exists():
            record=read(report)
            if record['spec']!=spec or record['output']!=inspect(out,key):raise ValueError('stale quantization')
        else:
            tmp=out.with_suffix('.'+ident(spec)+'.partial')
            start=time.monotonic()
            with (ROOT/'log'/(key+'-'+mode+'.log')).open('wb') as log:
                subprocess.run([EXE,*args,source,tmp,mode,'2'],stdout=log,stderr=log,check=True)
            seconds=time.monotonic()-start
            data=inspect(tmp,key)
            if data['unique']!=original['unique']:raise ValueError('tied tensor count')
            if mode in IQ and data['other']['token_embd.weight'][0]!='BF16':raise ValueError('embedding changed')
            if out.exists() and sha(out)!=data['sha256']:raise ValueError('existing artifact conflict')
            os.replace(tmp,out)
            record=dict(spec=spec,source=original,output=data,seconds=seconds)
            atomic(report,record)
        r=record['output']
        print(key,mode,r['projection_bpw'],r['whole_bpw'],r['projection_types'],r['other']['token_embd.weight'][0],flush=True)

if __name__=='__main__':
    for k in sys.argv[2:]:run(k,{'standard':TYPES,'importance':IQ}[sys.argv[1]])
