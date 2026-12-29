"""Produce one GGUF for each distinct frozen payload, using only the verified BF16 template."""
from pathlib import Path
import contextlib,io,json,sys,os
from runtime.export import export
from runtime.adapt import UPSTREAM
from walshlm.queue import atomic,read,sha
from evaluation.freeze import KEYS,FROZEN,gate

ROOT=Path('.local/gguf')
TREE=Path(os.environ.get('LLAMA_TREE','.local/src/llama-range'))
def wrap(key,folder,digest,draft=False):
    if key not in KEYS:raise ValueError('checkpoint')
    meta=read(folder/'walshlm.json')
    if digest!=meta['sha256']['packed.safetensors'] or digest!=sha(folder/'packed.safetensors'):
        raise ValueError('packed digest')
    template=ROOT/(key+'-bf16.gguf')
    seed=read(Path('results')/('gguf-'+key+'-Q2_K.json'))
    if seed['source']['sha256']!=sha(template) or seed['spec']['upstream']!=UPSTREAM:
        raise ValueError('unexpected template')
    spec=dict(key=key,digest=digest,template=seed['source']['sha256'],upstream=UPSTREAM,
        draft=draft,code={p:sha(p) for p in ['runtime/export.py','runtime/adapt.py','runtime/bundle.py']})
    path=ROOT/('preflight' if draft else 'locked')/(key+'-'+digest+'.gguf')
    path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_suffix('.json')
    if receipt.exists():
        r=read(receipt)
        if r['spec']!=spec or r['sha256']!=sha(path):raise ValueError('stale GGUF receipt')
    else:
        if path.exists():path.rename(path.with_suffix('.unverified'))
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            export(TREE,folder,template,path)
        r=dict(json.loads(out.getvalue()),spec=spec)
        if r['sha256']!=sha(path):raise ValueError('export changed')
        atomic(receipt,r)
    if not r['round_trip'] or r['projection_bytes']!=meta['projection_bytes'] or r['mode']!=meta['mode']:
        raise ValueError('round trip or size')
    print(key,r['mode'],digest[:12],r['file_bytes'],r['sha256'],flush=True)
    return path,r

def main(key,draft=False):
    if key not in KEYS:raise ValueError('checkpoint')
    if draft:
        row=read(Path('.local/grid')/key/'wide/wide-000.json')
        source=Path('.local/fitted')/key/row['id']
        record=read(Path('results/dev/fitted')/key/(row['id']+'.json'))
        if record['split']!='development':raise ValueError('development pilot only')
        return wrap(key,source,record['artifact'],True)
    board=read(FROZEN)['boards'][key]
    rows={}
    visited={}
    for label in sorted(board['methods']):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        root,entry,freeze=gate(key,label)
        if entry['kind']=='bf16':continue
        digest=entry['hashes']['packed.safetensors']
        if digest not in visited:visited[digest]=wrap(key,root,digest)[1]
        rows[label]=visited[digest]
    atomic(Path('results/bundles')/(key+'.json'),dict(key=key,freeze=freeze,files=rows))

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key!='--preflight':main(key,'--preflight' in sys.argv)
