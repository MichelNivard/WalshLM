"""Reproduce the exact public dataset files used by the split builders, without executing dataset code."""
from pathlib import Path
import sys,hashlib,subprocess,re,json,os

BASE=Path('.local/data')
INDEX=Path('configs/data-files.json')
PINS=json.loads(Path('configs/inputs.json').read_bytes())
SECONDARY=('Rowan/hellaswag','218ec52e09a7e7462a5400043bb9a69a41d06b76')

def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def valid(name,rev,source):
    if (name,rev)!=SECONDARY and (name not in PINS or PINS[name]['kind']!='dataset' or PINS[name]['sha']!=rev):
        raise ValueError('unpinned revision')
    if not re.fullmatch(r'[A-Za-z0-9._/-]+',source) or '..' in source or source.startswith('/'):
        raise ValueError('unexpected public filename')
def catalog():
    files=[]
    for f in sorted(BASE.glob('*/*/*/**/*')):
        if not f.is_file():continue
        owner,repo,rev,*path=f.relative_to(BASE).parts
        name=owner+'/'+repo
        source='/'.join(path)
        valid(name,rev,source)
        if f.suffix not in ('.gz','.parquet','.json','.jsonl','.py','.zip'):raise ValueError(f.name)
        files.append(dict(dataset=name,revision=rev,source=source,bytes=f.stat().st_size,sha256=digest(f)))
    expected={k for k,v in PINS.items() if v['kind']=='dataset'}
    if expected!={x['dataset'] for x in files}:raise ValueError('missing dataset')
    extra={f.name:digest(f) for f in sorted((BASE/'upstream').glob('*.zip'))}
    if set(extra)!={'piqa.zip','winogrande.zip'}:raise ValueError('upstream validation archives')
    paper=BASE/'python-edu/manifest.json'
    rows=json.loads(paper.read_bytes())
    for _,key,sha in rows:
        if not sha or not re.fullmatch(r'[a-f0-9]{40}',key) or digest(paper.parent/key)!=sha:raise ValueError('Python-Edu')
    if len(rows)!=960:raise ValueError('Python-Edu sample')
    return dict(files=files,archives=extra,python_edu=dict(entries=len(rows),manifest=digest(paper)))
def fetch():
    pin=json.loads(INDEX.read_bytes())
    for row in pin['files']:
        name,rev,source=[row[k] for k in ('dataset','revision','source')]
        valid(name,rev,source)
        dest=BASE/name/rev/source
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_name(dest.name+'.part')
            if not tmp.exists() or tmp.stat().st_size!=row['bytes']:
                subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','-C','-',
                    'https://huggingface.co/datasets/'+name+'/resolve/'+rev+'/'+source,'-o',tmp],check=True)
            if tmp.stat().st_size!=row['bytes'] or digest(tmp)!=row['sha256']:raise ValueError('source verification')
            os.replace(tmp,dest)
        if dest.stat().st_size!=row['bytes'] or digest(dest)!=row['sha256']:raise ValueError('file changed')
        print(name,source,flush=True)
    for module in ('scripts.upstream','scripts.python_edu'):
        subprocess.run([sys.executable,'-m',module],check=True)
def main(action):
    if action=='fetch':fetch()
    elif action not in ('verify','record'):raise ValueError('action')
    cur=catalog()
    if action=='record' and not INDEX.exists():
        with INDEX.open('x') as h:h.write(json.dumps(cur,sort_keys=True,indent=2)+'\n')
    if cur!=json.loads(INDEX.read_bytes()):raise ValueError('different inputs')
    print(len(cur['files']),'Hub files, two publisher archives,',cur['python_edu']['entries'],'source documents')
if __name__=='__main__':main(sys.argv[1])
