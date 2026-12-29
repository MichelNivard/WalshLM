"""Development-only prefix probe. Do not initialize any final panel."""
import tempfile
from pathlib import Path
from walshlm.data import development
from runtime.latency import Worker,TorchSession
from evaluation.deployed import prefixes,subset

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
            ref=prefixes(base,samples,chat,'cpu',root/'teacher',root/'teacher',True)
            if ref['summary']['metrics']['primary']['agreement_pct']!=100.:raise ValueError('teacher')
        with Worker('.local/range-cpu/bin',Path('.local/gguf')/(key+'-bf16.gguf'),root/'log',ctx=8192) as alt:
            scored=prefixes(alt,samples,chat,'cpu',root/'trial',root/'teacher',False)
            recovered=prefixes(None,samples,chat,'cpu',root/'trial',root/'teacher',False)
            if scored!=recovered:raise ValueError('recovery')
        print(key,ref['summary']['metrics']['primary'],scored['summary']['metrics']['primary'],flush=True)
        for a,b in zip(ref['items'],scored['items'],strict=True):
            for name in ('primary','end','first','full'):
                if a['metrics'][name][0]!=b['metrics'][name][0]:raise ValueError(name)
            if a['metrics']['full'][0]!=a['length']-1:raise ValueError('labels')
        if not chat and ref['summary']['kl_count']!=8:raise ValueError('streaming KL stride')
if __name__=='__main__':
    for key in ('SmolLM2-135M','SmolLM2-135M-Instruct'):test(key)
