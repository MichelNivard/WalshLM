"""Resolve public inputs once. Never silently follow a changed branch."""
import json, hashlib, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi(token=False)
path = Path("configs/inputs.json")
pins = json.loads(path.read_text()) if path.exists() else {}
pilot = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'

def pin(key, kind, requested=None):
    if key in pins:
        return
    r = api.repo_info(key, repo_type=kind, revision=requested, files_metadata=kind=="model")
    entry = dict(sha=r.sha, kind=kind, license=(r.card_data or {}).get("license"))
    if kind == "model":
        entry["files"] = {f.rfilename: [f.size, f.lfs.sha256 if f.lfs else f.blob_id] for f in r.siblings
            if '/' not in f.rfilename and (f.rfilename.endswith(('.safetensors','.json','.jinja')) or f.rfilename in ('LICENSE','README.md','merges.txt'))}
    print(key, r.sha, entry['license'],len(r.siblings),[f.rfilename for f in r.siblings[:4]],flush=True)
    pins[key] = entry
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pins, sort_keys=True, indent=2)+'\n')
    tmp.replace(path)

def fetch(key):
    entry=pins[key]
    folder=Path(".local/models")/key.split('/')[-1]
    folder.mkdir(exist_ok=True,parents=True)
    for name,(size,digest) in sorted(entry['files'].items(),key=lambda x:x[1][0]):
        dest=folder/name
        if key.endswith("135M") and not dest.exists():
            src=Path(".local/work/SmolLM2-calibration-study/experiment/source")/name
            if src.is_file() and src.stat().st_size==size:
                dest.hardlink_to(src)
        temp=dest.with_suffix(dest.suffix+'.'+entry['sha']+'.part')
        if not dest.exists() and (not temp.exists() or temp.stat().st_size!=size):
            url='https://huggingface.co/'+key+'/resolve/'+entry['sha']+'/'+name
            subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','--connect-timeout','20','-C','-','-o',str(temp),url],check=True)
        target=dest if dest.exists() else temp
        h=hashlib.sha256()
        git=hashlib.sha1(f'blob {size}\0'.encode())
        with target.open('rb') as f:
            while chunk:=f.read(2**20):
                h.update(chunk)
                if len(digest)==40: git.update(chunk)
        if target.stat().st_size!=size or digest not in (h.hexdigest(), git.hexdigest()):
            raise ValueError(f'Bad source file {target}')
        if target!=dest: temp.replace(dest)
        print(key, name, size, h.hexdigest(), flush=True)

if __name__=="__main__":
    if 'models' in sys.argv:
        for size in ['135M','1.7B']:
            for suffix in ['', '-Instruct']:
                k='HuggingFaceTB/SmolLM2-'+size+suffix
                pin(k,'model',pilot if size=='135M' and not suffix else None)
    if 'datasets' in sys.argv:
        failed=[]
        for k in ('HuggingFaceTB/smol-smoltalk HuggingFaceTB/smoltalk HuggingFaceFW/fineweb-edu '
                  'HuggingFaceH4/ultrachat_200k allenai/dolma3_mix-6T codeparrot/github-code-clean '
                  'allenai/ai2_arc allenai/openbookqa Rowan/hellaswag tau/commonsense_qa allenai/winogrande '
                  'ybisk/piqa mandarjoshi/trivia_qa TIGER-Lab/MMLU-Pro openai/gsm8k lighteval/big_bench_hard '
                  'google/IFEval gabrielmbmb/OpenRewriteEval HuggingFaceH4/mt_bench_prompts '
                  'Salesforce/wikitext allenai/c4 HuggingFaceTB/smollm-corpus').split():
            try: pin(k,'dataset', 'b08601e04326c79dfdd32d625aee71d232d685c3' if k=='Salesforce/wikitext' else None)
            except Exception as e:
                print(k,type(e).__name__,flush=True)
                failed.append(k)
        if failed: print('Unresolved:', failed)
    if 'fetch' in sys.argv:
        for k,e in sorted(pins.items(),key=lambda x:('135M' not in x[0],x[0])):
            if e['kind']=='model': fetch(k)
