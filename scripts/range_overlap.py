"""Descriptive audit of scale fields across checkpoints, reconstructed from every packed header."""
from pathlib import Path
import hashlib,sys,math
import numpy as np
from safetensors import safe_open
from walshlm.queue import atomic,read,sha,ident
from scripts.audit_public import require

MODES=('w4','pair','w2')
WIDTH=dict(w4=18,pair=12,w2=10)

def recover(mode,raw):
    """Independent header reader. Return zero unless the group spends a code on extra range."""
    kind,layout=mode.split('-')
    block=WIDTH[kind]
    v=np.asarray(raw,dtype='u1').reshape(-1)[4:]
    if layout=='wide':
        data=v.reshape(-1,block)
        lo,hi=data[:,0],data[:,1]
        return np.where(((lo+hi)%16==15)&(hi>=64),hi//16-3,0).astype('u1')
    require(layout=='page','format')
    data=v.reshape(-1,block*32)
    marked=np.flatnonzero(data[:,0]&1)
    result=np.zeros((len(data),32),'u1')
    for j in marked:
        h=int.from_bytes(data[j,:64].tobytes(),'little')
        mask=h>>1&0xffffffff
        require(mask>0,'empty extended page')
        pos=512-4*mask.bit_count()
        while mask:
            i=(mask&-mask).bit_length()-1
            result[j,i]=1+(h>>pos&15)
            pos+=4
            mask&=mask-1
        require(pos==512,'exponent area')
    return result.ravel()

def compare(a,b):
    require(a.shape==b.shape and a.ndim==1,'unaligned')
    sa,sb=a!=0,b!=0
    both=sa&sb
    inter=int(both.sum())
    union=int((sa|sb).sum())
    return dict(groups=len(a),left=int(sa.sum()),right=int(sb.sum()),intersection=inter,union=union,
                same_extension=int((both&(a==b)).sum()),jaccard=inter/union if union else None)

def readout(key,row):
    mode=row['method']
    record=row['summary']
    root=Path('.local/fitted')/key/record['method']
    source=root/'packed.safetensors'
    meta=read(root/'walshlm.json')
    c=meta['provenance']['config']
    require(meta['mode']==mode and c['key']==key and meta['provenance']['run']==record['method'],'metadata')
    require(c['seed']==1729 and c['A']==c['B']==1 and c['weighting']=='uniform' and not c['prose'],'treatment')
    require(sha(source)==record['artifact']==meta['sha256']['packed.safetensors'],'artifact')
    by={}
    with safe_open(source,framework='numpy') as q:
        for name,x in sorted(meta['projections'].items()):
            shape=x['shape']
            z=recover(mode,q.get_tensor(name))
            require(z.size*32==math.prod(shape),'shape')
            by[name]=z
    vals=np.concatenate(list(by.values()))
    expected=row['ranges']
    require(int((vals>0).sum())==expected['extended'] and len(vals)==expected['groups'],'fit log')
    counts={name:int((v>0).sum()) for name,v in by.items()}
    for part in expected['per_projection']:
        name='model.layers.'+str(part['layer'])+'.'+part['projection']+'.weight'
        require(counts[name]==part['extended'],'group count')
    stats=dict(artifact=record['artifact'],order=ident({k:len(v) for k,v in by.items()}),
        fields=hashlib.sha256(vals.tobytes()).hexdigest(),extensions=np.bincount(vals,minlength=17).tolist(),
        total=record['total'],references={k:d['total'] for k,d in row['references'].items()})
    return stats,by

def run(size):
    require(size in ('135M','1.7B'),'size')
    keys=['SmolLM2-'+size+v for v in ('','-Instruct')]
    refs={key:read(Path('results')/('range-quality-'+key+'.json'))['rows'] for key in keys}
    spec=dict(code=sha(__file__),size=size,source=ident(refs),split='development',seed=1729,A=1,B=1)
    cache=Path('.local/overlap')/ident(spec)
    counts={}
    for mode in [a+'-'+b for a in MODES for b in ('wide','page')]:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        dest=cache/(mode+'.json')
        if not dest.exists():
            files={}
            groups=[]
            for key,rows in refs.items():
                row,=[r for r in rows if r['method']==mode]
                files[key],by=readout(key,row)
                groups.append(by)
            require(len({x['order'] for x in files.values()})==1,'pairing')
            require(len({x['artifact'] for x in files.values()})==2,'identical models')
            a,b=groups
            pair={k:compare(a[k],b[k]) for k in a}
            total=compare(*[np.concatenate(list(g.values())) for g in groups])
            for z in total.keys()-{'jaccard'}:require(total[z]==sum(t[z] for t in pair.values()),'aggregate')
            record=dict(files=files,total=total,matrices=pair)
            atomic(dest,dict(spec=ident(spec),hash=ident(record),record=record))
        r=read(dest)
        require(r['spec']==ident(spec) and r['hash']==ident(r['record']),'checkpoint')
        counts[mode]=r['record']
        print(size,mode,counts[mode]['total'],flush=True)
    atomic(Path('results')/('range-overlap-'+size+'.json'),dict(spec=spec,counts=counts,
        definition='Left is Base. Right is Instruct. Compare the same named matrix and row-major group. '
          'Same extension counts equal nonzero extra exponent indices within a layout. Unextended groups excluded from union.'))
if __name__=='__main__':
    for size in sys.argv[1:]:run(size)
