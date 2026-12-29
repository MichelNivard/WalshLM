"""Reconcile the public sizes, file digests, tensor coverage and rates of every shipped or measured format."""
import sys
from scripts.audit_lock import LOCK,sha256
from scripts.audit_public import cost,close
from scripts.quality_tables import KEYS,DATA,ident,digest,require,read,table

FORMATS={'Q2_K','Q3_K_M','Q4_K_M','IQ2_S','IQ3_XXS','IQ4_NL'}

def arithmetic(d,src):
    require(sha256(d['sha256']) and sum(d['projection_types'].values())==src['projections'],'tensor coverage')
    projection,other,header=(d[k] for k in ('projection_bytes','other_tensor_bytes','metadata_and_padding'))
    require(min(projection,other,header)>0 and projection+other+header==d['file_bytes'],'accounting')
    close(d['file_bpw'],d['file_bytes']*8/src['unique_parameters'])
    close(d['tensor_bpw'],(projection+other)*8/src['unique_parameters'])
    close(d['projection_bpw'],projection*8/src['weights'])

def standard(d,record):
    for k in ('sha256','file_bytes','projection_bytes','projection_types'):
        require(d[k]==record[k],'GGUF reference')
    require(d['metadata_and_padding']==record['container_bytes'] and
            d['other_tensor_bytes']==sum(x[2] for x in record['other'].values()),'GGUF metadata')
    require(d['embedding_type']==record['other']['token_embd.weight'][0],'embedding type')

def packed(k,file,safe,gguf,src):
    require(file['round_trip'] and file['matrices']==src['projections'] and
            file['spec']['key']==k and not file['spec']['draft'],'GGUF export')
    require(file['spec']['digest']==safe['sha256'] and
            file['file']==k+'-'+safe['sha256']+'.gguf','weight source')
    for field in ('sha256','mode','projection_bytes','file_bytes','other_tensor_bytes','metadata_and_padding'):
        require(file[field]==gguf[field],'GGUF payload')
    require(gguf['matrix_scales_included_bytes']==safe['matrix_scales_included_bytes']==src['projections']*4,
            'matrix gains')

def panel(key,lock):
    source=read(DATA/('source-'+key+'.json'))
    data=read(DATA/'storage'/'deployment'/(key+'.json'))
    bundle=read(DATA/'bundles'/(key+'.json'))
    entries=lock['boards'][key]['methods']
    require(data['key']==bundle['key']==source['key']==key and data['source']==ident(source),'identity')
    require(data['freeze']==bundle['freeze']==ident(lock) and not data['draft'],'release manifest')
    require(data['script']==digest('scripts/storage.py'),'storage version')
    require(data['unique_parameters']==source['unique_parameters'] and data['projection_weights']==source['weights'],
        'model sizes')
    rows=data['rows']
    require(rows.keys()==entries.keys()|FORMATS and bundle['files'].keys()==entries.keys()-{'bf16'},'panel')
    for label,formats in rows.items():
        require(set(formats)=={'gguf','safetensors'},'format keys')
        g,s=formats['gguf'],formats['safetensors']
        if label in FORMATS:
            ref=read(DATA/('gguf-'+key+'-'+label+'.json'))
            require(s is None and g['mode']==label,'conventional')
            standard(g,ref['output'])
            standard(rows['bf16']['gguf'],ref['source'])
        else:
            m=entries[label]
            mode=m.get('mode','bf16')
            require(s['mode']==g['mode']==mode,'format')
            require(s['projection_bytes']==g['projection_bytes']==m['projection_bytes']==cost(source,mode),
                    'expected payload')
            require(s['other_tensor_bytes']==2*(source['unique_parameters']-source['weights']),'BF16 residuals')
            field='model.safetensors' if label=='bf16' else 'packed.safetensors'
            require(s['sha256']==m['hashes'][field],'locked bytes')
            if label!='bf16':
                ref=bundle['files'][label]
                require(ref['spec']['template']==rows['bf16']['gguf']['sha256'],'template')
                packed(key,ref,s,g,source)
        for fmt,d in formats.items():
            if d is None:continue
            arithmetic(d,source)
            yield dict(checkpoint=key,method=label,format=fmt,mode=d['mode'],sha256=d['sha256'],
                projection_weights=source['weights'],unique_parameters=source['unique_parameters'],
                embedding=d.get('embedding_type','BF16'),projection_bytes=d['projection_bytes'],
                scale_bytes_in_projection=d['matrix_scales_included_bytes'],other_tensor_bytes=d['other_tensor_bytes'],
                header_and_padding=d['metadata_and_padding'],file_bytes=d['file_bytes'],
                projection_bpw=d['projection_bpw'],tensor_bpw=d['tensor_bpw'],file_bpw=d['file_bpw'])

def run(verify):
    lock=read(LOCK)
    rows=[]
    seen={}
    for key in KEYS:
        for row in panel(key,lock):
            tag=row['sha256']
            unique={k:v for k,v in row.items() if k!='method'}
            require(seen.setdefault(tag,unique)==unique,'inconsistent file')
            rows.append(row)
    print(len(seen),'distinct files')
    table('storage',rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
