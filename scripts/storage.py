"""Reconcile tensor spans, projection budgets and file sizes with one denominator for each source."""
from pathlib import Path
import math,sys,json
from walshlm.queue import atomic,read,sha,ident
from evaluation.freeze import KEYS,FROZEN,gate
from runtime.conventional import TYPES,IQ,ROOT

WIDTH={'nv':18,'w4':18,'pair':12,'w2':10,'d4':10,'d4x':10}
def spans(path):
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<=2**24:raise ValueError('header')
        tensors=json.loads(f.read(n))
    tensors.pop('__metadata__',None)
    last=0
    for name,e in sorted(tensors.items(),key=lambda x:x[1]['data_offsets'][0]):
        a,b=e['data_offsets']
        size={'BF16':2,'U8':1}[e['dtype']]*math.prod(e['shape'])
        if a!=last or b-a!=size or size<=0:raise ValueError('bad tensor '+name)
        last=b
    if 8+n+last!=path.stat().st_size:raise ValueError('payload gap')
    return tensors,8+n

def reconcile(src,mode,projection,other,header,total,digest,types):
    n,w=src['unique_parameters'],src['weights']
    if (total!=projection+other+header or min(other,projection,header)<=0
            or sum(types.values())!=src['projections'] or len(digest)!=64):raise ValueError('accounting')
    if mode=='bf16' and projection!=2*w:raise ValueError('reference precision')
    charge=None
    if mode.split('-')[0] in WIDTH:
        charge=4*src['projections']
        if w%32 or projection!=charge+w//32*WIDTH[mode.split('-')[0]]:raise ValueError('budget')
    return dict(mode=mode,sha256=digest,projection_bytes=projection,projection_types=types,
        matrix_scales_included_bytes=charge,other_tensor_bytes=other,metadata_and_padding=header,
        file_bytes=total,projection_bpw=8*projection/w,tensor_bpw=8*(other+projection)/n,file_bpw=8*total/n)

def safe(src,path,digest,mode,original=None):
    if sha(path)!=digest:raise ValueError('safetensors digest')
    tensors,header=spans(path)
    if original is None:
        if mode!='bf16':raise ValueError('source')
        original=tensors
    if set(original)!=set(tensors):raise ValueError('tensor names')
    counts=[0,0]
    sizes=[0,0]
    num=0
    for name,t in tensors.items():
        ref=original[name]
        if ref['dtype']!='BF16':raise ValueError('source dtype')
        weights=math.prod(ref['shape'])
        proj=name.endswith('_proj.weight')
        counts[proj]+=weights
        a,b=t['data_offsets']
        sizes[proj]+=b-a
        num+=int(proj)
        if mode=='bf16' or not proj:
            if t['dtype']!='BF16' or t['shape']!=ref['shape']:raise ValueError('dense')
        elif (weights%32 or t['dtype']!='U8' or t['shape']!=[weights//32*WIDTH[mode.split('-')[0]]+4]):
            raise ValueError('packed')
    if (sum(counts)!=src['unique_parameters'] or counts[1]!=src['weights'] or num!=src['projections']
            or 'lm_head.weight' in tensors or 'model.embed_tokens.weight' not in tensors):raise ValueError('coverage')
    return reconcile(src,mode,sizes[1],sizes[0],header,path.stat().st_size,digest,{mode:num})

def standard(src,tag,d):
    f=ROOT/(src['key']+'-'+tag+'.gguf')
    if d['unique']!=src['unique_parameters'] or sha(f)!=d['sha256']:raise ValueError('GGUF digest')
    row=reconcile(src,tag,d['projection_bytes'],sum(t[2] for t in d['other'].values()),
        d['container_bytes'],f.stat().st_size,d['sha256'],d['projection_types'])
    if row['file_bpw']!=d['whole_bpw'] or row['projection_bpw']!=d['projection_bpw']:raise ValueError('denominator')
    row['embedding_type']=d['other']['token_embd.weight'][0]
    return row

def custom(src,mode,path,d):
    if (not d['round_trip'] or d['mode']!=mode or sha(path)!=d['sha256'] or
            d['matrices']!=src['projections'] or path.stat().st_size!=d['file_bytes']):raise ValueError('export')
    return reconcile(src,mode,d['projection_bytes'],d['other_tensor_bytes'],d['metadata_and_padding'],
        d['file_bytes'],d['sha256'],{mode:d['matrices']})

def check(key,draft=False):
    if key not in KEYS:raise ValueError('unknown model')
    src=read(Path('results')/('source-'+key+'.json'))
    labels={}
    freeze=None if draft else ident(read(FROZEN))
    if draft:
        labels['bf16']=Path('.local/models')/key,'bf16',src['sha256']['model.safetensors']
        labels['original']=Path('.local/initial')/key/'nv','nv',read(Path('results/dev/initial')/key/'nv.json')['artifact']
        for variant in ('wide','page'):
            for j in range(3):
                r=read(Path('.local/grid')/key/variant/f'{variant}-{j:03}.json')
                mode=r['recipe']['mode']
                score=read(Path('results/dev/fitted')/key/(r['id']+'.json'))
                labels[mode]=Path('.local/fitted')/key/r['id'],mode,score['artifact']
    else:
        for name in read(FROZEN)['boards'][key]['methods']:
            p,e,revision=gate(key,name)
            if revision!=freeze:raise ValueError('wrong selection')
            labels[name]=p,e.get('mode','bf16'),e['hashes']['model.safetensors' if name=='bf16' else 'packed.safetensors']
    source=labels['bf16'][0]/'model.safetensors'
    original,_=spans(source)
    rows={}
    for label,(folder,mode,digest) in labels.items():
        if mode=='bf16':
            path=source
            d=read(Path('results')/('gguf-'+key+'-Q2_K.json'))['source']
            gg=standard(src,mode,d)
        else:
            path=folder/'packed.safetensors'
            gg=None
            if draft and '135M' in key and mode!='nv':
                file=ROOT/(key+'-'+mode+'.gguf')
                gg=custom(src,mode,file,read(ROOT/'log'/(file.stem+'.json')))
            elif not draft or ('1.7B' in key and mode=='w4-wide'):
                file=ROOT/('preflight' if draft else 'locked')/(key+'-'+digest+'.gguf')
                rec=read(file.with_suffix('.json'))
                if rec['spec']['digest']!=digest or rec['spec']['draft']!=draft:raise ValueError('lineage')
                gg=custom(src,mode,file,rec)
        sf=safe(src,path,digest,mode,original)
        if gg and gg['projection_bytes']!=sf['projection_bytes']:raise ValueError('export mismatch')
        rows[label]=dict(safetensors=sf,gguf=gg)
    for tag in (*TYPES,*IQ):
        record=read(Path('results')/('gguf-'+key+'-'+tag+'.json'))
        if record['source']['sha256']!=rows['bf16']['gguf']['sha256']:raise ValueError('conventional source')
        rows[tag]=dict(safetensors=None,gguf=standard(src,tag,record['output']))
    receipt=dict(key=key,draft=draft,freeze=freeze,source=ident(src),unique_parameters=src['unique_parameters'],
        projection_weights=src['weights'],rows=rows,script=sha(__file__))
    dest=Path('results/storage')/('development' if draft else 'deployment')/(key+'.json')
    if dest.exists() and read(dest)!=receipt:raise ValueError('changed accounting')
    atomic(dest,receipt)
    print(key,len(rows),sum(bool(a) for r in rows.values() for a in r.values()),'files',flush=True)

if __name__=='__main__':
    for k in [x for x in sys.argv[1:] if x!='--preflight'] or KEYS:check(k,'--preflight' in sys.argv)
