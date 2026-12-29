"""Audit an independently generated study tree. Emit counts and hashes only."""
from pathlib import Path
import sys,subprocess
from walshlm.queue import atomic,read,sha

def equal(first,second):
    if first.samefile(second):raise ValueError('shared output')
    a=sha(first)
    if a!=sha(second):raise ValueError('changed bytes '+first.name)
    return a
def proof(again):
    metadata=read(again/'.local/rerun.json')
    if metadata['revision']!=subprocess.check_output(['git','-C',again,'rev-parse','HEAD'],text=True).strip():
        raise ValueError('checkout revision')
    arrays={}
    for folder,count in [('splits',23),('variants',6),('clean',5),('auxdraws',10)]:
        root=Path('.local')/folder
        names=sorted(f.relative_to(root) for f in root.rglob('*.npy'))
        if len(names)!=count or set(names)!={p.relative_to(again/root) for p in (again/root).rglob('*.npy')}:
            raise ValueError('array coverage '+folder)
        entries=[]
        for name in names:
            part={}
            for suffix in ('.npy','.json'):
                p=root/name.with_suffix(suffix)
                part[suffix[1:]]=equal(p,again/p)
            entries.append(part)
        arrays[folder]=dict(count=len(entries),digests=entries)
    results=Path('results')
    records={}
    historical={}
    for glob in ('source-*','split-*','clean-*','additional-*','aux-draws-*','aux-validated-*','teacher-calibration-*',
                 'extra-preflight','extra-clean','prompt-check','task-preflight'):
        group=list(results.glob(glob+'.json'))
        if not group:raise ValueError(glob)
        for f in group:
            if f.stem!='extra-preflight' or sha(f)==sha(again/f):
                records[f.stem]=equal(f,again/f)
                continue
            # The historical audit predates the --clean path. Only that checker ID may differ.
            original,replayed=read(f),read(again/f)
            prior='8e0aa539545fc147682c12df99860b744447fe845469cf5c2e24ac25b012bc8b'
            active=sha(again/'evaluation/extra_check.py')
            if (f.samefile(again/f) or original['script']!=prior or replayed['script']!=active or
                    dict(original,script=active)!=replayed):raise ValueError('changed original audit')
            historical[f.stem]=dict(original=sha(f),replay=sha(again/f),original_checker=prior,current_checker=active,
                difference='script digest only, all other fields identical')
    receipt=dict(worktree=metadata['revision'],inputs='shared pinned source snapshots and public corpora',
        data_index=sha('configs/data-files.json'),arrays=arrays,reports=records,historical=historical,checker=sha(__file__))
    atomic(results/'split-reproduction.json',receipt)
    print(sum(x['count'] for x in arrays.values()),'paired arrays and indices,',len(records),'reports identical,',len(historical),'checker version difference')
if __name__=='__main__':proof(Path(sys.argv[1]))
