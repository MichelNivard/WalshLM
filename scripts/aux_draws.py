"""Independent calibration extensions for finalists. Screen official references before sampling."""
from pathlib import Path
import sys
from transformers import AutoTokenizer
from scripts.clean_chat import supplement
from scripts.more_data import protect_existing,build_chat,build_base
from walshlm.queue import atomic,read,sha
from evaluation.freeze import KEYS

def generate(key):
    if key not in KEYS:raise ValueError('bad checkpoint')
    tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
    index,seen,hashes=protect_existing(key)
    supplement(index)
    for folder in ('variants','clean'):
        for file in sorted((Path('.local')/folder/key).glob('*.json')):
            for r in read(file)['rows']:
                seen.add(r['origin'])
                hashes.add(r['sha'])
    initial=len(seen)
    data={}
    for seed in ([3253,5051] if '135M' in key else [3253]):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        run=build_chat if key.endswith('Instruct') else build_base
        data[str(seed)]=run(key,tok,index,seen,hashes,seed)
    summary=dict(key=key,prior_origins=initial,new_origins=len(seen)-initial,draws=data,
                 code={p:sha(p) for p in ['scripts/more_data.py','scripts/aux_draws.py',
                     'scripts/clean_chat.py','walshlm/split.py','scripts/base_data.py']})
    if summary['new_origins']!=sum(t['examples'] for d in data.values() for t in d if t['name']!='short'):
        raise ValueError('overlap between auxiliary draws')
    atomic(Path('results')/('aux-draws-'+key+'.json'),summary)
    print(key,'additional independent origins',len(seen)-initial,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:generate(key)
