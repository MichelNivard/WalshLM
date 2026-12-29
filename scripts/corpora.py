"""Private, resumable downloads of fixed public inputs. Verify before renaming."""
from pathlib import Path
import hashlib, json, subprocess, sys
from huggingface_hub import HfApi

sources={
    "Salesforce/wikitext":["wikitext-103-raw-v1/train-00000-of-00002.parquet","wikitext-2-raw-v1/test-00000-of-00001.parquet"],
    "HuggingFaceTB/smol-smoltalk":["data/train-00000-of-00004.parquet","data/test-00000-of-00001.parquet"],
    "HuggingFaceTB/smollm-corpus":["python-edu/train-00000-of-00002.parquet","cosmopedia-v2/train-00000-of-00104.parquet"],
    "HuggingFaceTB/smoltalk":["data/all/train-00000-of-00009.parquet","data/all/test-00000-of-00001.parquet"],
    "HuggingFaceH4/ultrachat_200k":["data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"],
    "codeparrot/github-code-clean":["data/train-00000-of-00880.parquet"],
    "allenai/c4":["en/c4-validation.00000-of-00008.json.gz"]
}
def download(key,rev,name,info):
    path=Path('.local/data')/key/rev/name
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+'.part')
    url=f'https://huggingface.co/datasets/{key}/resolve/{rev}/{name}'
    if not path.exists() and (not part.is_file() or part.stat().st_size!=info.size):
        subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--connect-timeout','20','-C','-','-o',str(part),url],check=True)
    raw=path if path.exists() else part
    sha=hashlib.sha256()
    git=hashlib.sha1(f'blob {info.size}\0'.encode())
    with raw.open('rb') as f:
        while b:=f.read(2**20):
            sha.update(b)
            if not info.lfs: git.update(b)
    expected=info.lfs.sha256 if info.lfs else info.blob_id
    if raw.stat().st_size!=info.size or expected!=(sha.hexdigest() if info.lfs else git.hexdigest()):
        raise RuntimeError(f'Bad hash {name}')
    if path!=raw: part.rename(path)
    print(json.dumps(dict(source=key,revision=rev,name=name,sha256=sha.hexdigest(),size=info.size)),flush=True)

def files(key,rev,names):
    api=HfApi(token=False)
    if names is None:
        files=api.dataset_info(key,revision=rev,files_metadata=True).siblings
        names=[f.rfilename for f in files if f.rfilename.endswith(('.parquet','.json','.jsonl','.zip','.py'))
              and ('train-' not in f.rfilename or key in ('openai/gsm8k','gabrielmbmb/OpenRewriteEval','HuggingFaceH4/mt_bench_prompts'))
              and (key!='mandarjoshi/trivia_qa' or f.rfilename.startswith('rc.nocontext/validation'))
              and (key!='allenai/winogrande' or 'winogrande_xl/' in f.rfilename or f.rfilename=='winogrande.py')]
    entries=api.get_paths_info(key,paths=names,revision=rev,repo_type="dataset")
    by_name={f.path:f for f in entries}
    for name in names: download(key,rev,name,by_name[name])

if __name__=="__main__":
    pins=json.load(open("configs/inputs.json"))
    errors=[]
    for key,pin in pins.items():
        if pin['kind']!='dataset' or (key in sources)!=('corpus' in sys.argv): continue
        try: files(key,pin['sha'],sources.get(key))
        except Exception as e:
            errors.append(key)
            print(key,type(e).__name__,str(e)[:150],file=sys.stderr,flush=True)
    if errors: raise SystemExit(errors)
