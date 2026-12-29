"""Reproduce the offline prompt oracle. Requires a prepared ROCm Python environment."""
from pathlib import Path
import subprocess,os,json,hashlib,zipfile,sys
SMOLL='438be18dae658a638f3a6976fdf5190bb6d68619'
LIGHT='ea46419a93fb390e8f694f7c6c64c1e684487c9d'
NLTK='550b6625bcef1f2abff2ff770a5a0d272c9c6b2a'

def run(*cmd):subprocess.run(cmd,check=True)
def get(url,path,digest):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix('.partial')
        run('curl','-fsSL','--retry','4',url,'-o',temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=digest:raise ValueError(path.name)
        os.replace(temp,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(path.name)

def setup(verify_only=False):
    ref=json.loads(Path('results/prompt-check.json').read_text())
    for fname,digest in ref['sha256'].items():
        if Path(fname).name!=fname:raise ValueError('name')
        get(f'https://raw.githubusercontent.com/huggingface/smollm/{SMOLL}/text/evaluation/smollm2/'+fname,
            Path('.local/refs')/fname,digest)
    z=Path('.local/nltk/punkt_tab.zip')
    get(f'https://raw.githubusercontent.com/nltk/nltk_data/{NLTK}/packages/tokenizers/punkt_tab.zip',
        z,'e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106')
    # NLTK 3.9 redirects the old resource path to the plain-text tables.
    # Avoid a network request from LightEval's legacy directory guard.
    (z.parent/'tokenizers/punkt').mkdir(parents=True,exist_ok=True)
    english=z.parent/'tokenizers/punkt_tab/english'
    english.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(z) as f:
        for name in ('abbrev_types.txt','collocations.tab','ortho_context.tab','sent_starters.txt'):
            (english/name).write_bytes(f.read('punkt_tab/english/'+name))
    repo=Path('.local/src/lighteval')
    if not repo.exists():
        run('git','init',repo)
        run('git','-C',repo,'fetch','--depth','1','https://github.com/huggingface/lighteval.git',LIGHT)
        run('git','-C',repo,'checkout','--detach',LIGHT)
    run(sys.executable,'evaluation/reference.py')
    if not verify_only:
        args=['uv','pip','install','--python',sys.executable,'--no-deps','--target','.local/eval-packages']
        run(*args,'-r','configs/evaluation.lock')
        run(*args,repo)
        run('uv','pip','install','--python',sys.executable,'--target','.local/conversion',
            'protobuf==4.25.8','sentencepiece==0.2.1')
    env=dict(os.environ,NLTK_DATA=str(Path('.local/nltk').resolve()),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=os.pathsep.join(str(Path('.local',p).resolve())
        for p in ('reference','eval-packages','conversion')))
    subprocess.run([sys.executable,'-m','evaluation.compare'],env=env,check=True)
    if json.loads(Path('results/prompt-check.json').read_text())!=ref:raise ValueError('different prompt or scoring check')
    print('reference cross-check reproduced')
if __name__=='__main__':setup('--verify-only' in sys.argv)

