"""Synthetic scorer and cached judge checks. Do not run any model on benchmark data."""
from pathlib import Path
import tempfile,sys
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from evaluation import chat_run as c,judge,auxiliary as a,inference
from walshlm.queue import atomic,read,sha
from walshlm.chat import dev_cases

def test(device):
    data,meta=c.panels()
    tok=AutoTokenizer.from_pretrained('.local/models/SmolLM2-135M-Instruct',local_files_only=True)
    stats={}
    for name,panel in data.items():
        answers=[]
        for r in panel:
            x=c.encode(tok,r[0],c.messages(name,r),a.CFG[name+'_tokens'])
            synth=dict(text='test',ids=[12],length=1,reason='eos',empty=False,truncated=False)
            answers.append(c.reply_stats(name,r,synth,1))
        assert c.summary(name,answers)['all']['n']==len(panel)
        stats[name]=len(answers)
    qtok=AutoTokenizer.from_pretrained('.local/models/Qwen2.5-7B-Instruct',local_files_only=True)
    x,y=[{str(row[0]):[w,w] for row in data['mt']} for w in ('word','phrase')]
    questions=judge.pairs(data['mt'],x,y,qtok)
    assert len(questions)==320
    probe=[dict(id=i,turn=1,category='test',votes=[u,v],truncated=[False,False],**a.reconcile(u,v))
        for i,(u,v) in enumerate([(1,-1),(-1,1),(1,1),(1,None),(0,0),(1,0)])]
    checks=judge.summarize(probe)['all']
    assert [checks[k] for k in ('win','loss','tie','invalid','disagreement','reversals')]==[1,1,3,1,2,1]
    model=AutoModelForCausalLM.from_pretrained('.local/models/SmolLM2-135M-Instruct',local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
    fixture=list(dev_cases())[::32]
    batch=[c.encode(tok,str(i),turns,8) for i,(fam,n,turns,target) in enumerate(fixture)]
    targets=judge.chunked(model,tok,batch,device,chunk=256)
    direct=inference.generate(model,tok,batch,device)
    seg=judge.chunked(model,tok,batch,device,chunk=9)
    assert all(v['length']<=8 for v in seg)
    result=dict(device=device,synthetic=stats,pair_requests=len(questions),adjudication=checks,fixtures=len(batch),
        normal_matches=sum(u==v for u,v in zip(direct,targets)),nine_token_matches=sum(u==v for u,v in zip(direct,seg)),
        code={f:sha(f) for f in ('evaluation/chat_run.py','evaluation/judge.py','evaluation/inference.py')})
    print(result)
    atomic(Path('results')/('chat-fixture-'+device+'.json'),result)
if __name__=='__main__':test(sys.argv[1])
