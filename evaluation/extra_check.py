"""Pin additional generation inputs and re-screen training and development against the official version."""
import re,json,sys
from collections import Counter
import numpy as np
from transformers import AutoTokenizer
from pathlib import Path
from . import auxiliary as a
from walshlm.queue import atomic,ident,read,sha
from walshlm.split import Filter
from walshlm.chat import dev_cases
from walshlm.data import split
from walshlm.variants import private

def scan(clean=False):
    from walshlm import guarded
    a.fetch()
    mt=a.mt_panel()
    bench=list(a.diagnostics())
    rewrites=list(a.rewrite_panel())
    for _,_,q,r in mt:
        for turn in (1,2):
            assert len(a.judge_prompt(q,r,['x','y'],['a','b'],turn))==2
    checks={k:Filter() for k in ('questions','references','behavior')}
    for _,_,q,r in mt:
        checks['questions'].add(q)
        if r:checks['references'].add(r)
    for _,_,_,messages,_ in bench:
        checks['behavior'].add([m['content'] for m in messages])
    collisions=[]
    counts=Counter()
    def test(name,i,parts):
        counts[name]+=1
        for kind,index in checks.items():
            reason=index.reason(parts)
            if reason:collisions.append([name,i,kind,reason])
    for j,(_,_,messages,_) in enumerate(dev_cases()):
        test('generated-dev',j,[m['content'] for m in messages])
    lengths={}
    for root in sorted(Path('.local/splits').glob('SmolLM2-*')):
        key=root.name
        tok=AutoTokenizer.from_pretrained(Path('.local/models')/key,local_files_only=True)
        if key.endswith('Instruct'):
            def length(turns):
                return len(tok.apply_chat_template(turns,tokenize=True,add_generation_prompt=True))
            lengths[key]=dict(rewrite=max(length(t) for _,_,t,_ in rewrites),
                behavior=max(length(t) for _,_,_,t,_ in bench),
                mt_without_answers=max(length([dict(role='user',content=q[0]),dict(role='assistant',content=''),
                    dict(role='user',content=q[1])]) for _,_,q,_ in mt))
            if max(lengths[key].values())+2*a.CFG['mt_tokens']>8192:raise ValueError('check limits')
        names=[(p.stem,False) for p in root.glob('*.json') if not p.name.startswith('test-')]
        names.extend((p.stem,True) for p in (Path('.local/variants')/key).glob('*.npy'))
        for name,extra in sorted(names):
            it=private(key,name) if extra else split(key,name)
            if clean:it=guarded.load(key,name,extra)
            for i,(r,x) in enumerate(it):
                raw=tok.decode(x[:,0],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                if key.endswith('Instruct'):
                    parts=re.split(r'<\|im_start\|>(?:user|assistant|system)\n|<\|im_end\|>',raw)
                else:parts=[raw]
                test(key+'-'+name,i,[p.strip() for p in parts if p.strip()])
    print('checked',sum(counts.values()),'matches',len(collisions),list(Counter((z[2],z[3]) for z in collisions).items()))
    atomic(Path('.local/extra-overlap-clean.json' if clean else '.local/extra-overlap.json'),collisions)
    meta=dict(config=sha('configs/chat-eval.json'),code=sha(a.__file__),script=sha(__file__),lengths=lengths,
        rewrite=ident(rewrites),rewrite_count=len(rewrites),mt=ident(mt),mt_count=len(mt),behavior=ident(bench),
        behavior_count=len(bench),checked=dict(counts),matches=len(collisions),audit_sample=a.sample(rewrites,32),
        sampling=dict(mt=a.sample(mt),behavior=a.sample(bench),rewrite=a.sample(rewrites)))
    atomic(Path('results/extra-clean.json' if clean else 'results/extra-preflight.json'),meta)
    if clean and collisions:raise ValueError('inspect before scoring')
if __name__=='__main__':scan('--clean' in sys.argv)

