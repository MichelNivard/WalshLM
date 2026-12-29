"""Pin the public local judge independently of the compression inputs."""
from pathlib import Path
import json,sys,hashlib,time
from huggingface_hub import HfApi,hf_hub_download

KEY='Qwen/Qwen2.5-7B-Instruct'
PATH=Path('configs/judge.json')
if __name__=='__main__':
    if not PATH.exists():
        r=HfApi(token=False).model_info(KEY,files_metadata=True)
        files={f.rfilename:[f.size,f.lfs.sha256 if f.lfs else f.blob_id] for f in r.siblings
               if '/' not in f.rfilename and (f.rfilename.endswith(('.safetensors','.json','.jinja')) or
                                              f.rfilename in ('merges.txt','LICENSE','README.md'))}
        pin=dict(id=KEY,revision=r.sha,license=(r.card_data or {}).get('license'),files=files)
        PATH.write_text(json.dumps(pin,sort_keys=True,indent=2)+'\n')
    pin=json.loads(PATH.read_bytes())
    print(pin['id'],pin['revision'],pin['license'],sum(v[0] for v in pin['files'].values()),flush=True)
    if 'fetch' in sys.argv:
        d=Path('.local/models')/KEY.split('/')[-1]
        for name,(size,digest) in sorted(pin['files'].items(),key=lambda x:x[1][0]):
            if Path(name).name!=name:raise ValueError('name')
            p=d/name
            if not p.exists():
                print('fetch',name,size,round(time.time()),flush=True)
                for k in range(5):
                    try:
                        hf_hub_download(pin['id'],name,revision=pin['revision'],token=False,local_dir=d)
                        break
                    except Exception as e:
                        print('retry',k,type(e).__name__,flush=True)
                        time.sleep(10*2**k)
            if p.stat().st_size!=size:raise ValueError(name)
            with p.open('rb') as f:
                h=hashlib.sha256() if len(digest)==64 else hashlib.sha1(f'blob {size}\0'.encode())
                while chunk:=f.read(1048576):h.update(chunk)
            if h.hexdigest()!=digest:raise ValueError(name)
            print('checked',name,round(time.time()),flush=True)
