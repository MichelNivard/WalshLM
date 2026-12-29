"""Extract the pinned AMD development packages under the workspace without system changes."""
import hashlib,json,subprocess,sys
from pathlib import Path
profile='--profiler' in sys.argv
if profile:sys.argv.remove('--profiler')
index=json.loads(Path('configs/profiler-packages.json' if profile else 'configs/hip-packages.json').read_text())
root=Path('.local/profiler' if profile else '.local/hip')
root.mkdir(parents=True,exist_ok=True)
for name,meta in index.items():
    if len(sys.argv)>1 and name not in sys.argv[1:]: continue
    dest=root/(name+'.deb')
    mark=root/(name+'.ok')
    if mark.exists() and mark.read_text()==meta['SHA256']:continue
    tmp=dest.with_suffix('.partial')
    if not dest.exists():
        url='https://repo.radeon.com/rocm/apt/6.4.4/'+meta['Filename']
        if not tmp.exists() or tmp.stat().st_size!=int(meta['Size']):
            subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','-C','-','-o',str(tmp),url],check=True)
    file=dest if dest.exists() else tmp
    with file.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['SHA256']:raise ValueError(name)
    if file!=dest:file.replace(dest)
    subprocess.run(['dpkg-deb','-x',str(dest),str(root/'staging')],check=True)
    mark.write_text(meta['SHA256'])
    print(name,meta['Size'],flush=True)
