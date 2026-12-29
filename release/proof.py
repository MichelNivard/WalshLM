"""Verify the sealed release ledger in a public checkout with no model or network dependency."""
import sys,re
from scripts.quality_tables import DATA,KEYS,ident,table,read,require,digest,metrics
from pathlib import Path

BACKENDS=('decoded','ggml-cpu','triton','ggml-hip')
MUST={'verification.json','packed.safetensors','walshlm.json','LICENSE','NOTICE.md','README.md','model.gguf',
      'SHA256SUMS','tokenizer.json','tokenizer_config.json','config.json','generation_config.json'}

def valid(h,n=64):
    require(bool(re.fullmatch('[a-f0-9]{'+str(n)+'}',h)),'digest')

def verify_record(key,q,backend,checksum):
    require(q['key']==key and q['backend']==backend and q['checksums']==checksum,'wrong package')
    require(len(q['cases'])==6 and len({r['input'] for r in q['cases']})==6,'reference prompts')
    metrics(q['total'],[r['stats'] for r in q['cases']])
    for r in q['cases']:
        valid(r['input'])
        valid(r['top'])
        n,loss,m,c=r['stats']
        require(n>0 and loss>=0 and 0<=m<=n and 0<=c<=n,'case')
    require(len(q['generated'])==1+int(key.endswith('Instruct')),'turn count')
    for g in q['generated']:
        require(g['characters']>0 and 0<g['generated']<=q['steps']==24 and type(g['eos']) is bool,'generation')
        valid(g['input'])
        valid(g['sha256'])
    if backend=='ggml-hip':require(q['buffers']=={'ROCm0':168},'GPU projections')
    return ident([[(r['input'],r['stats'][0]) for r in q['cases']],q['generated'][0]['input']])

def proof(key,rate,locked):
    variant='Instruct' if key.endswith('Instruct') else 'Base'
    tag='SmolLM2-1.7B-'+variant+'-WalshLM-'+rate+'bpw'
    name='MichelNivard/'+tag
    d=read(DATA/'releases'/(tag+'.json'))
    m=d['manifest']
    valid(d['revision'],40)
    valid(m['loader'],40)
    valid(m['loader_hash'])
    require(d['url']=='https://huggingface.co/'+name+'/tree/'+d['revision'],'pinned URL')
    require((m['name'],m['rate'],m['key'],m['freeze'])==(name,rate,key,ident(locked)),'lock')
    files=m['files']
    require(MUST<=set(files) and all(Path(f).name==f for f in files),'coverage')
    for f,h in files.items():
        valid(h['sha256'])
        require(h['bytes']>0,'empty file')
    entry=locked['boards'][key]['methods'][rate]
    require(files['packed.safetensors']['sha256']==entry['hashes']['packed.safetensors'],'frozen weights')
    root=DATA/'public-reload'/tag
    download=read(root/'download.json')
    require(download['anonymous'] and download['matching'] and download['receipt']==ident(d)
        and download['revision']==d['revision'] and download['name']==name and download['files']==files
        and download['total']==sum(x['bytes'] for x in files.values()),'download')
    require(download['script']==digest('release/anonymous.py'),'anonymous checker')
    require(set(m['local'])==set(BACKENDS),'backends')
    ref=read(DATA/'fixture'/(key+'.json'))
    require(ref['freeze']==m['freeze'] and ref['teacher']==files['verification.json']['sha256']
        and ref['script']==digest('release/fixture.py') and ref['key']==key,'reference panel')
    match=read(DATA/'choices'/(key+'.json'))['methods'][rate]['match']
    labels=dict(bf16='bf16',original='original',matched=match,strongest='strongest')
    markers=set()
    for label in labels.values():
        c=ref['methods'][label]
        artifact='model.safetensors' if label=='bf16' else 'packed.safetensors'
        require(c['artifact']==locked['boards'][key]['methods'][label]['hashes'][artifact],'wrong control')
        metrics(c['total'],[z['stats'] for z in c['cases']])
        markers.add(ident([(r['input'],r['stats'][0]) for r in c['cases']]))
    require(len(markers)==1,'mixed control prompts')
    inputs=set()
    rows=[]
    for backend in BACKENDS:
        fn=backend+'.json'
        path=root/fn
        x=read(path)
        v=digest(path)
        require(v==m['local'][backend]==digest(DATA/'local-reload'/tag/fn),'different public replay')
        require(x['script']==digest('release/verify.py') and x['mode']==entry['mode'],'loader')
        inputs.add(verify_record(key,x,backend,files['SHA256SUMS']['sha256']))
        require(ident([(r['input'],r['stats'][0]) for r in x['cases']]) in markers,'changed fixture')
        summary=x['total']
        row=dict(checkpoint=key,rate=rate,model=name,url=d['url'],revision=d['revision'],loader=m['loader'],
            loader_hash=m['loader_hash'],backend=backend,file_count=len(files),total_bytes=download['total'],
            packed_bytes=files['packed.safetensors']['bytes'],gguf_bytes=files['model.gguf']['bytes'],
            sha256=v,cases=len(x['cases']),targets=summary['n'],turns=len(x['generated']),
            output_tokens=sum(r['generated'] for r in x['generated']),stops=sum(r['eos'] for r in x['generated']))
        for k in ('perplexity','agreement_pct','accuracy_pct'):
            row['fixture_'+k]=summary[k]
            for col,label in labels.items():row[col+'_'+k]=ref['methods'][label]['total'][k]
        rows.append(row)
    require(len(inputs)==1,'inputs differ by backend')
    return rows,inputs.pop()

def run(verify):
    f=read('configs/locked.json')
    rows=[]
    common={}
    for key in KEYS[-2:]:
        for rate in ('4.5','3','2.5'):
            part,h=proof(key,rate,f)
            require(common.setdefault(key,h)==h,'changed prompts')
            rows.extend(part)
    require(len(rows)==24 and len({x['model'] for x in rows})==6 and
        len({(x['loader'],x['loader_hash']) for x in rows})==1,'release panel')
    coll=DATA/'releases'/'collection.json'
    if coll.exists():
        d=read(coll)
        require(set(d['items'])=={x['model'] for x in rows} and
                d['url'].startswith('https://huggingface.co/collections/MichelNivard/'),'collection')
    table('public-verification',rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
