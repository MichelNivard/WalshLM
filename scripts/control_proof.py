"""Cross-check a separate build against the reference before packaging."""
from pathlib import Path
import sys,json
from scripts.controls import read,sha,atomic,ident,KEYS,TRIAL,INDEX,check,Run
from evaluation.freeze import path

def compare(other,preflight):
    if other.resolve()==Path('.').resolve():raise ValueError('use a separate work tree')
    index=TRIAL if preflight else INDEX
    if sha(index)!=sha(other/index):raise ValueError('manifest')
    reports=[]
    for key,rows in read(index).items():
        for label,entry in rows['entries'].items():
            if preflight and label not in ('original','cross-00'):continue
            base=path(key,entry)
            if base.samefile(other/base) or (base/'packed.safetensors').samefile(other/base/'packed.safetensors'):
                raise ValueError('shared objects')
            check(base,entry['hashes'])
            check(other/base,entry['hashes'])
            proof=dict(key=key,label=label,hashes=entry['hashes'],bytes=(base/'packed.safetensors').stat().st_size)
            if entry.get('run'):
                root=Path('.local/runs')/entry['run']
                if root.samefile(other/root):raise ValueError('shared run directory')
                a,b=Run(root),Run(other/root)
                if a.verify(True)!=b.verify(True) or not a.done or a.spec!=b.spec:raise ValueError('training coverage')
                for u,v in zip(a.done,b.done,strict=True):
                    if u['sha256']!=v['sha256'] or any(u['metrics'][k]!=v['metrics'][k] for k in ('student_sha','teacher_sha')):
                        raise ValueError('inconsistent reproduction')
                starts=[e for line in (b.path/'events.jsonl').read_text().splitlines() if (e:=json.loads(line))['event']=='start']
                if not starts or starts[0]['completed']!=0:raise ValueError('incomplete rebuild')
                proof.update(run=entry['run'],layer_checksums=[r['sha256'] for r in b.done],
                             teacher=[r['metrics']['teacher_sha'] for r in b.done],student=[r['metrics']['student_sha'] for r in b.done],
                             device=starts[0]['device'],seconds=read(b.path/'complete.json')['time']-starts[0]['time'])
            print(key,label,len(proof.get('teacher',[])),flush=True)
            reports.append(proof)
    if {r['key'] for r in reports}!=set(KEYS) or (preflight and len(reports)!=6):raise ValueError('coverage')
    out=Path('results')/('nvfp4-preflight.json' if preflight else 'nvfp4-rebuild.json')
    atomic(out,dict(separate_outputs=True,inputs='shared pinned sources and calibration sets',
        code={f:sha(f) for f in ('scripts/controls.py','scripts/control_proof.py')},records=reports))

if __name__=='__main__':compare(Path(sys.argv[1]),'--preflight' in sys.argv)
