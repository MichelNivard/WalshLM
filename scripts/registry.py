"""Verify completed experiments and publish only experiment metadata and statistics."""
from pathlib import Path
import hashlib,json,sys
from walshlm.queue import Run,atomic,read,sha,ident

def registry(incremental=False):
    # A progress snapshot can retain previously verified entries. Always do a full recheck at freeze.
    public=Path('results/registry.json')
    prior=read(public) if incremental and public.exists() else {}
    reused=0
    excluded=read(Path('results/superseded.json'))
    records={}
    for path in sorted(Path('.local/grid').glob('*/*/*.json')):
        item=read(path)
        key=path.parents[1].name
        rid=item['id']
        r=Run(Path('.local/runs')/rid)
        summary=Path('results/dev/fitted')/key/(rid+'.json')
        artifact=Path('.local/fitted')/key/rid/'packed.safetensors'
        record=read(summary)
        end=read(r.path/'complete.json')
        if rid in prior:
            saved=prior[rid]
            if (saved['manifest']!=end['manifest'] or saved['eval_sha256']!=sha(summary) or
                saved['artifact_sha256']!=record['artifact'] or saved['superseded']!=(rid in excluded) or
                item['result_sha']!=saved['eval_sha256'] or not artifact.is_file()):
                raise ValueError('changed experiment '+rid)
            records[rid]=saved
            reused+=1
            continue
        r.verify(True)
        if sha(summary)!=item['result_sha'] or record['artifact']!=end['result']['file_sha'] or sha(artifact)!=record['artifact']:
            raise ValueError('bad run '+rid)
        starts=[e for e in map(json.loads,(r.path/'events.jsonl').read_text().splitlines()) if e['event']=='start']
        stats=[v['metrics'] for v in r.done]
        if len(stats)!=end['result']['layers']:raise ValueError('layer coverage')
        cfg={k:v for k,v in r.cfg.items() if k not in ('dependencies','source')}
        obj=dict(experiment=path.stem,superseded=rid in excluded,config=cfg,manifest=end['manifest'],python=r.spec['python'],
                 files={Path(k).name:v for k,v in r.spec['files'].items()},devices=[s['device'] for s in starts],
                 git=[s['revision'] for s in starts],seconds=end['time']-starts[0]['time'],eval_sha256=sha(summary),
                 artifact_sha256=record['artifact'],layers=len(stats),peak_allocated=max(m['peak'] for m in stats),
                 input_tokens=stats[0]['input_tokens'],assistant_tokens=stats[0]['assistant_tokens'],
                 residuals=[m['details']['out'] for m in stats],attention=[m['details']['post'] for m in stats])
        records[rid]=obj
    print(len(records)-reused,'runs verified,',reused,'previous verification records retained')
    atomic(Path('results/registry.json'),records)
if __name__=='__main__':registry('--incremental' in sys.argv)
