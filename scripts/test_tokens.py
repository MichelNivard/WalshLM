"""Independent token-scorer cross-check on development data and a real deployed CPU GGUF."""
from pathlib import Path
import tempfile,sys
import torch,numpy as np
from walshlm.dev import measure,grouped
from walshlm.data import development
from walshlm.queue import atomic,read,sha
from evaluation.tokens import loaded,evaluate,aggregate,compare
from runtime.client import Worker

def check(key,device):
    chat=key.endswith('Instruct')
    records=development(key)
    if chat:
        batch=next(grouped(records))
        ds=[records[i] for i in batch if len(records[i][1])>=2][:6]
    else:ds=records[:2]
    models={}
    paths={}
    rows={}
    with tempfile.TemporaryDirectory(dir='.local') as root:
        teacher=Path(root)/'bf16'
        for mode in ('bf16','nv','pair'):
            folder=Path('.local/models')/key if mode=='bf16' else Path('.local/initial')/key/mode
            models[mode]=loaded(key,folder,mode,'decoded',device)
            control=measure(models[mode],models['bf16'],ds,chat,device)
            p=Path(root)/mode
            rows[mode]=evaluate(models[mode],ds,chat,device,p,teacher,mode=='bf16')
            again=evaluate(None,ds,chat,device,p,teacher,mode=='bf16')
            assert rows[mode]==again
            for point in control:
                item,=[x for x in rows[mode] if x['origin']==point['id']]
                for field in ('first','end','full','primary'):
                    a=point['stats' if field=='primary' else field]
                    b=item['metrics'][field]
                    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-9)
            paths[mode]=aggregate(rows[mode])
            print(key,mode,paths[mode]['metrics']['primary'],flush=True)
            if device=='cpu':
                gguf=Path('.local/gguf')/(key+'-'+mode+'.gguf')
                with Worker('.local/build-cpu/bin',gguf,Path(root)/'worker.log',ctx=max(len(a) for r,a in ds),
                            seqs=len(ds),threads=2) as worker:
                    trial=evaluate(worker,ds,chat,device,Path(root)/('ggml-'+mode),teacher)
                    paths['ggml-'+mode]=aggregate(trial)
        for k in ('nv','pair'):
            paths[k]['contrast']=compare(rows[k],rows['bf16'])
        from scripts.quality_tables import check_record
        teacher=dict(method='bf16',items=rows['bf16'],summary=paths['bf16'])
        check_record(teacher,teacher,chat)
        for k in ('nv','pair'):
            check_record(dict(method=k,items=rows[k],summary=paths[k],bf16=paths[k]['contrast']),teacher,chat)
        if paths['bf16']['kl']!=0:raise ValueError('teacher KL')
    return dict(key=key,dataset='development fixture',samples=len(ds),device=device,metrics=paths)

if __name__=='__main__':
    device=sys.argv[1]
    result=[check(k,device) for k in ('SmolLM2-135M','SmolLM2-135M-Instruct')]
    atomic(Path('results/token-fixture-'+device+'.json'),result)

