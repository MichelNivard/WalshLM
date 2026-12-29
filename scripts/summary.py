"""Development only. Always show original NVFP4 and both top-1 measures."""
from pathlib import Path
import csv, json, math, sys, tempfile, time, os

PARAMS=dict(seed='',keep='',metric='',passes='',weighting='',emphasis=False,prose=False,
            variant='default',direction='nearest',radial=False,nonlinear=False,damp=0.,shrink=0.,window='',kl='',sweep='')
def read(path):return json.loads(path.read_bytes())

def summarize(root):
    key=root.name
    excluded=read(Path('results/superseded.json'))
    rows=[]
    for p in list((Path('results/dev/initial')/key).glob('*.json'))+list(root.glob('*/*.json')):
        record=read(p)
        if 'id' in record:
            rid=record['id']
            run=Path('.local/runs')/rid
            item=read(Path('results/dev/fitted')/key/(rid+'.json'))
            cfg=read(run/'spec.json')['config']
            end=read(run/'complete.json')
            start=json.loads((run/'events.jsonl').read_text().splitlines()[0])['time']
            if end['result']['file_sha']!=item['artifact']:raise ValueError('artifact mismatch')
            n=cfg['mode']
            name=('matched NVFP4' if n=='nv' else n)
            info=(name,cfg['A'],cfg['B'],cfg['mix'],end['result']['projection_bytes'],round(end['time']-start,2))
        else:
            item=record
            n=item['method']
            name={'bf16':'BF16','nv':'original NVFP4','seedlm':'paper SeedLM'}.get(n,n+' weight-only')
            rid='initial'
            cfg={}
            info=(name,0,0,'',read(Path('.local/initial')/key/n/'walshlm.json')['projection_bytes'] if n!='bf16' else
                   2*read(Path('results/source-'+key+'.json'))['weights'],'')
        t=item['total']
        g=item['generated_scores']
        rows.append([key,*info,t['n'],t['perplexity'],t['agreement_pct'],t['accuracy_pct'],item['primary'],
                    *[g.get(s,'NA') for s in ['constraints','rewrite','memory']],rid,item['artifact'],p.parent.name if cfg else 'initial',
                    *[cfg.get(k,v) for k,v in PARAMS.items()],int(rid in excluded)])
    def priority(r):
        return (['BF16','original NVFP4','paper SeedLM'].index(r[1]) if r[1] in ('BF16','original NVFP4','paper SeedLM') else 4,
                r[2],r[3],r[4],r[1],r[17],r[15])
    return sorted(rows,key=priority)

def main():
    header=['checkpoint','method','A','B','norm_mix','projection_bytes','fit_wall_s','n','perplexity','BF16_agreement_pct',
            'next_token_accuracy_pct','selection_score','constraints','rewrite','memory','run_id','artifact_sha256','stage',*PARAMS,'superseded']
    allrows=[]
    for key in sorted(Path('results/dev/initial').glob('SmolLM2-*')):
        root=Path('.local/grid')/key.name
        rows=summarize(root)
        if not any(r[1]=='original NVFP4' for r in rows):raise ValueError('missing comparator')
        allrows.extend(rows)
        print(root.name,sum(r[17] in ('cross','recheck') and not r[-1] for r in rows),'of 64 cross,',len(rows),'total including controls')
    out=Path('results/development.csv')
    if not allrows:raise ValueError('no results')
    with out.with_suffix('.tmp').open('w',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows([header,*allrows])
    out.with_suffix('.tmp').replace(out)
if __name__=='__main__': main()
