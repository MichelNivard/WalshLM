"""Reconcile checkpoint shape-based budgets with actual safetensors entries."""
from pathlib import Path
import math,json,sys
from walshlm.model import source_tensors
from walshlm.queue import read,sha,atomic

def inspect(key):
    src=Path('.local/models')/key
    cfg=read(src/'config.json')
    pin=read(Path('configs/inputs.json'))['HuggingFaceTB/'+key]
    assert pin['license']=='apache-2.0'
    files={p.name:sha(p) for p in src.glob('*.safetensors')}
    assert files and all(h==pin['files'][n][1] for n,h in files.items())
    with source_tensors(src) as data:
        shapes={k:v.get_slice(k).get_shape() for k,v in data.items()}
        assert all(v.get_slice(k).get_dtype()=='BF16' for k,v in data.items())
    unique=sum(math.prod(v) for k,v in shapes.items() if not (cfg['tie_word_embeddings'] and k=='lm_head.weight'))
    proj={k:v for k,v in shapes.items() if k.endswith('_proj.weight')}
    layers=cfg['num_hidden_layers']
    assert len(proj)==7*layers and all(v[1]%32==0 for v in proj.values())
    h=cfg['hidden_size']; intermediate=cfg['intermediate_size']
    kv=h*cfg['num_key_value_heads']//cfg['num_attention_heads']
    expected={'q':[h,h],'k':[kv,h],'v':[kv,h],'o':[h,h],'gate':[intermediate,h],'up':[intermediate,h],'down':[h,intermediate]}
    for k,v in proj.items():assert v==expected[k.split('.')[-2].split('_')[0]]
    count=sum(math.prod(s) for s in proj.values())
    budget=[count//32*n+4*len(proj) for n in (18,12,10)]
    if '1.7B' in key: assert budget==[905970336,603980448,503317152]
    out=dict(key=key,revision=pin['sha'],license=pin['license'],sha256=files,unique_parameters=unique,
        layers=layers,projections=len(proj),weights=count,groups=count//32,budget_bytes=budget,shapes=expected,
        architecture={k:cfg[k] for k in ('num_attention_heads','num_key_value_heads','rope_theta','tie_word_embeddings','max_position_embeddings')},
        tokenizer_sha=sha(src/'tokenizer.json'))
    atomic(Path('results')/('source-'+key+'.json'),out)
    print(key,unique,count,budget,flush=True)
for k in sys.argv[1:]:inspect(k)
