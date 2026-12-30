"""Development-only prefix probe. Do not initialize any final panel."""
import tempfile
from pathlib import Path
from walshlm.data import development
from runtime.latency import Worker,TorchSession
from evaluation.deployed import prefixes,subset,cache_probe
from scripts.deployment_tables import verify_cache,check_record

def test(key):
    chat=key.endswith('Instruct')
    rows=[(dict(row,domain='dev'),x) for row,x in development(key)]
    samples=subset(rows,chat)
    if len(samples)!=(8 if chat else 3):raise ValueError('strata')
    if not chat:samples=samples[:1]
    else:samples=sorted(samples,key=lambda v:len(v[1]))[:2]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=Path('.local/models')/key
        with TorchSession(folder,'cpu-bf16') as base:
            if cache_probe(base,samples)['incremental']['n']!=4:raise ValueError('cache length')
            ref=prefixes(base,samples,chat,'cpu',root/'teacher',root/'teacher',True)
            if ref['summary']['metrics']['primary']['agreement_pct']!=100.:raise ValueError('teacher')
        with Worker('.local/range-cpu/bin',Path('.local/gguf')/(key+'-bf16.gguf'),root/'log',ctx=8192) as alt:
            probe=cache_probe(alt,samples)
            scored=prefixes(alt,samples,chat,'cpu',root/'trial',root/'teacher',False,base)
            recovered=prefixes(None,samples,chat,'cpu',root/'trial',root/'teacher',False,object())
            if scored!=recovered:raise ValueError('recovery')
            full=scored['summary']['metrics']['full']
            if scored['drift']['n']!=full['n'] or scored['drift']['flips']!=full['n']-full['matches']:
                raise ValueError('reference drift')
            verify_cache(dict(scored,cache_probe=probe,spec=dict(reference=dict(runtime='torch'))))
            delta=scored['summary']['metrics']['primary']['nll']-ref['summary']['metrics']['primary']['nll']
            check_record(dict(scored,method='candidate',bf16=dict(excess_nll=delta)),ref,chat)
            print('ggml vs torch',scored['drift'],flush=True)
        print(key,ref['summary']['metrics']['primary'],scored['summary']['metrics']['primary'],flush=True)
        for a,b in zip(ref['items'],scored['items'],strict=True):
            for name in ('primary','end','first','full'):
                if a['metrics'][name][0]!=b['metrics'][name][0]:raise ValueError(name)
            if a['metrics']['full'][0]!=a['length']-1:raise ValueError('labels')
        for (_,x),row in zip(samples,scored['items'],strict=True):
            mask=x[1:,1] if chat else x[1:,0]*0+1
            for name,start,end in [('1_4',0,4),('5_128',4,128),('129_512',128,512),
                                   ('513_2048',512,2048),('2049_plus',2048,None)]:
                if row['metrics']['positions_'+name][0]!=mask[start:end].sum():
                    raise ValueError('chunk shifted the position labels')
        if not chat and ref['summary']['kl_count']!=8:raise ValueError('streaming KL stride')
if __name__=='__main__':
    for key in ('SmolLM2-135M','SmolLM2-135M-Instruct'):test(key)
