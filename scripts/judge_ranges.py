"""Recover a stalled public judge shard. Restrict retries to bounded per-file ranges."""
from pathlib import Path
import json,shutil,os,sys,hashlib
from scripts.ranges import transfer
from scripts.judge_input import KEY,PATH

def main():
    m=json.loads(PATH.read_bytes())
    folder=Path('.local/models')/KEY.split('/')[-1]
    if m['id']!=KEY:raise ValueError('wrong model')
    for fname,(size,digest) in sorted(m['files'].items(),key=lambda x:x[1][0]):
        if not fname.endswith('.safetensors'):
            f=folder/fname
            if len(digest)==40:
                h=hashlib.sha1(f'blob {size}\0'.encode()+f.read_bytes()).hexdigest()
            else:
                with f.open('rb') as z:h=hashlib.file_digest(z,'sha256').hexdigest()
            if h!=digest:raise ValueError(fname)
            continue
        dest=folder/(fname+'.'+m['revision']+'.part')
        options=list((folder/'.cache/huggingface/download').glob('*.'+digest+'.incomplete'))
        if not dest.exists() and options:
            p,=options
            with p.open('rb') as f:
                if os.lseek(f.fileno(),0,os.SEEK_HOLE)!=p.stat().st_size:raise ValueError('sparse prefix')
            tmp=dest.with_suffix('.copy')
            shutil.copyfile(p,tmp)
            tmp.replace(dest)
        print(fname,flush=True)
        transfer(KEY,m['revision'],fname,size,digest,workers=2)
if __name__=='__main__':main()
