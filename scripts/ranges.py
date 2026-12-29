"""Resumable public checkpoint download. Commit only after checking the publisher's full SHA-256."""
import concurrent.futures,hashlib,json,sys,os,time,threading,shutil
from pathlib import Path
import requests

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def download(name):
    key='HuggingFaceTB/'+name
    m=json.load(open('configs/inputs.json'))[key]
    return transfer(key,m['sha'],'model.safetensors',*m['files']['model.safetensors'])

def transfer(key,rev,filename,size,expected,workers=5):
    name=key.split('/')[-1]
    folder=Path('.local/models')/name
    dest=folder/filename
    if Path(filename).name!=filename:raise ValueError('bad filename')
    if dest.exists():
        if digest(dest)!=expected:raise ValueError('bad checkpoint')
        return
    base=folder/(filename+'.'+rev+'.part')
    prefix=base.stat().st_size if base.exists() else 0
    url=f'https://huggingface.co/{key}/resolve/{rev}/{filename}'
    root=folder/('ranges-'+rev+('' if filename=='model.safetensors' else '-'+filename))
    root.mkdir(exist_ok=True,parents=True)
    bs=16*1024**2
    pieces=[(i,min(size,i+bs)) for i in range(prefix,size,bs)]
    session=threading.local()
    def get(job):
        i,end=job
        path=root/f'{i}-{end}'
        tmp=path.with_suffix('.partial')
        if not hasattr(session,'http'):
            session.http=requests.Session()
        if path.exists() and path.stat().st_size==end-i:return path
        for attempt in range(16):
            start=i+(tmp.stat().st_size if tmp.exists() else 0)
            if start==end:
                tmp.replace(path)
                break
            if start>end:raise ValueError('range overrun')
            try:
                with session.http.get(url,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'},
                                      timeout=(30,70),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{size}':
                        raise ValueError(f'bad range response {r.status_code}')
                    with tmp.open('ab') as out:
                        for chunk in r.iter_content(2**17):out.write(chunk)
                        out.flush()
                        os.fsync(out.fileno())
                if tmp.stat().st_size==end-i:
                    tmp.replace(path)
                    print('done',i,end,round(time.time()),flush=True)
                    break
            except requests.RequestException as exc:
                print(i,type(exc).__name__,attempt,flush=True)
                time.sleep(min(60,2**attempt))
        if not path.exists():raise RuntimeError('failed range')
        return path
    print('prefix',prefix,'total',size,'segments',len(pieces),flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        parts=list(pool.map(get,pieces))
    temp=folder/('checked-'+rev+'-'+filename+'.tmp')
    with temp.open('wb') as out:
        for path in ([base] if prefix else [])+parts:
            with path.open('rb') as f:shutil.copyfileobj(f,out,2**20)
    if temp.stat().st_size!=size or digest(temp)!=expected:raise ValueError('bad reconstructed checkpoint')
    temp.replace(dest)
    print('verified',name,size,expected,flush=True)
if __name__=='__main__': download(sys.argv[1])
