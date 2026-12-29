"""Resolve a reproducible subset of Python-Edu metadata via anonymous Software Heritage."""
from pathlib import Path
import concurrent.futures, gzip, hashlib, json, os, re, threading, time
import numpy as np
import pyarrow.parquet as pq
import requests

local=threading.local()
root=Path('.local/data/python-edu')
def fetch(row):
    i,key,n=row
    if not re.fullmatch('[a-f0-9]{40}',key): raise ValueError('invalid identifier')
    p=root/key
    if not hasattr(local,'session'): local.session=requests.Session()
    for attempt in range(3):
        try:
            if not p.exists():
                r=local.session.get(f'https://softwareheritage.s3.amazonaws.com/content/{key}',timeout=30)
                if r.status_code in (403,404): return i,key,None
                r.raise_for_status()
                raw=gzip.decompress(r.content) if r.content[:2]==b'\x1f\x8b' else r.content
            else: raw=p.read_bytes()
            if key not in (hashlib.sha1(raw).hexdigest(), hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()):
                raise ValueError('source identifier mismatch')
            if not p.exists():
                tmp=p.with_suffix('.partial')
                tmp.write_bytes(raw)
                tmp.replace(p)
            return i,key,hashlib.sha256(raw).hexdigest()
        except (requests.RequestException,EOFError,gzip.BadGzipFile):
            time.sleep(2**attempt)
    return i,key,None

def main():
    root.mkdir(exist_ok=True,parents=True)
    path=next(Path('.local/data/HuggingFaceTB/smollm-corpus').glob('*/python-edu/*.parquet'))
    rows=next(pq.ParquetFile(path).iter_batches(batch_size=40000)).to_pylist()
    chosen=[]
    repos=set()
    seen=set()
    for idx in np.random.default_rng(9377).permutation(len(rows)):
        row=rows[idx]
        repo=row['repo_name']
        if not 6000<=row['length_bytes']<=26000 or repo in repos or row['blob_id'] in seen: continue
        chosen.append((int(idx),row['blob_id'],row['length_bytes']))
        repos.add(repo)
        seen.add(row['blob_id'])
        if len(chosen)==960: break
    print('first',fetch(chosen[0]),flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        out=[]
        for r in pool.map(fetch,chosen):
            out.append(r)
            if len(out)%100==0:print(len(out),sum(x[2]!=None for x in out),flush=True)
    tmp=root/'manifest.tmp'
    tmp.write_text(json.dumps(out))
    tmp.replace(root/'manifest.json')
if __name__=='__main__':main()
