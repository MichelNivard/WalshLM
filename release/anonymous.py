"""Anonymous releases only. Run from a fresh public clone and an empty model cache."""
from pathlib import Path
import os,re,sys,time,hashlib,subprocess
import requests
from .publish import ALL,LEDGER,HUB,repo,title,match
from .prepare import ITEMS
from .verify import checksums
from walshlm.queue import atomic,read,sha,ident
from huggingface_hub.hf_api import ModelInfo

ROOT=Path('.local/anonymous')
def anonymous():
    if any(os.getenv(k) for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HF_TOKEN_PATH')):
        raise RuntimeError('clear token variables')
    home=Path(os.environ['HF_HOME']).resolve()
    if any((home/p).exists() for p in ('token','stored_tokens','hub','xet')):
        raise RuntimeError('need an empty cache')
    if any((Path('.local')/n).exists() for n in ('models','inputs','splits','fitted','release','initial','rehearsal','work')):
        raise ValueError('use a fresh clone')
    http=requests.Session()
    http.trust_env=False
    return http

def get(session,url,headers):
    session.cookies.clear()
    r=session.get(url,headers=dict(headers,**{'Accept-Encoding':'identity'}),timeout=(30,90),stream=True)
    for response in [*r.history,r]:
        if (not response.request.url.startswith('https://') or 'Authorization' in response.request.headers or
            'Cookie' in response.request.headers):
            r.close()
            raise ValueError('unexpected transport or identity')
    r.raise_for_status()
    return r

def fetch_one(http,url,path,record):
    size=record['bytes']
    expected=record['sha256']
    def valid(p):
        return p.is_file() and not p.is_symlink() and p.stat().st_size==size and sha(p)==expected
    if path.exists():
        if not valid(path):raise ValueError('existing file changed '+path.name)
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name('.'+path.name+'.part')
    if tmp.is_symlink():raise ValueError('symlink')
    tries=0
    while not tmp.exists() or tmp.stat().st_size<size:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        start=tmp.stat().st_size if tmp.exists() else 0
        # The Hub supports range requests for large files. Restart small blobs from byte zero.
        ranged=size>=32*2**20
        end=min(start+32*2**20,size)
        headers={'Range':f'bytes={start}-{end-1}'} if ranged else {}
        try:
            with get(http,url,headers) as res:
                if ranged and (res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{size}'):
                    raise ValueError('bad range')
                if not ranged and res.status_code!=200:raise ValueError('expected full file')
                with tmp.open('ab' if ranged else 'wb') as stream:
                    for part in res.iter_content(2**17):stream.write(part)
                    stream.flush()
                    os.fsync(stream.fileno())
                if tmp.stat().st_size!=(end if ranged else size):raise requests.ConnectionError('short read')
                print(path.name,tmp.stat().st_size,size,flush=True)
                tries=0
        except requests.RequestException as exc:
            tries+=1
            if tries>=12:raise RuntimeError('failed public download '+path.name) from None
            print(path.name,'retry',tries,type(exc).__name__,flush=True)
            time.sleep(min(2**tries,60))
    if not valid(tmp):raise ValueError('hash mismatch '+path.name)
    os.replace(tmp,path)

def pinned(key,r):
    receipt=LEDGER/(title(key,r)+'.json')
    if subprocess.check_output(['git','show','HEAD:'+str(receipt)])!=receipt.read_bytes():
        raise ValueError('uncommitted release')
    d=read(receipt)
    m=d['manifest']
    if (m['name']!=repo(key,r) or m['key']!=key or m['rate']!=r or not set(m['files'])<=ITEMS
        or not re.fullmatch('[a-f0-9]{40}',d['revision'])):raise ValueError('receipt mismatch')
    return d

def fetch(key,r):
    d=pinned(key,r)
    http=anonymous()
    name=repo(key,r)
    revision=d['revision']
    with get(http,f'{HUB}/api/models/{name}/revision/{revision}?blobs=true',{}) as res:
        m=ModelInfo(**res.json())
    files=d['manifest']['files']
    if match(m,name,files)!=revision:raise ValueError('remote revision changed')
    dest=ROOT/name/revision
    for filename,record in sorted(files.items(),key=lambda x:x[1]['bytes']):
        url=f'{HUB}/{name}/resolve/{revision}/{filename}'
        fetch_one(http,url,dest/filename,record)
    if checksums(dest)|{'SHA256SUMS'}!=set(files) or {p.name for p in dest.iterdir()}!=set(files):
        raise ValueError('manifest coverage')
    audit=dict(receipt=ident(d),revision=revision,name=name,files=files,total=sum(f['bytes'] for f in files.values()),
        anonymous=True,matching=True,script=sha(__file__))
    atomic(Path('results/public-reload')/title(key,r)/'download.json',audit)
    print('anonymous download passed',name,revision,audit['total'],flush=True)

def replay(key,r,backend,exe=None):
    if backend not in ('decoded','triton','ggml-cpu','ggml-hip'):raise ValueError(backend)
    d=pinned(key,r)
    root=Path('results/public-reload')/title(key,r)
    if read(root/'download.json')['receipt']!=ident(d):raise ValueError('download proof')
    for f in ('walshlm/packed.py','walshlm/loader.py','release/verify.py','runtime/client.py','runtime/worker.cpp',
              'runtime/latency.py','runtime/qualification.py','runtime/adapt.py','runtime/walsh-hip.h','runtime/walsh-cpu.h'):
        if subprocess.check_output(['git','show',d['manifest']['loader']+':'+f])!=Path(f).read_bytes():
            raise ValueError('different pinned loader '+f)
    from .verify import replay as verify
    anonymous().close()
    folder=ROOT/repo(key,r)/d['revision']
    out=root/(backend+'.json')
    verify(folder,backend,out,exe)
    if sha(out)!=d['manifest']['local'][backend]:
        raise ValueError('public replay differs from local evidence')
    print('identical replay',repo(key,r),backend,sha(out),flush=True)

def main(action,*args):
    for key,r in ALL:
        if action=='download':fetch(key,r)
        elif action=='verify':replay(key,r,*args)
        else:raise ValueError(action)
if __name__=='__main__':main(*sys.argv[1:])
