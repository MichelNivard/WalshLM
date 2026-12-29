"""Offline release checks. The teacher file contains predictions on original smoke prompts only."""
from pathlib import Path
import tempfile,hashlib,sys,re,os
import torch,numpy as np
from transformers import AutoTokenizer
from walshlm.queue import atomic,read,sha,ident
from walshlm.chat import render,prompt
from walshlm.metrics import score,summarize
from runtime.latency import TorchSession,Worker
from runtime.qualification import weights

CASES=[
    ('At the end of the pier, an old brass bell rang twice before the last boat came into view.',
     'If the bell rings twice every hour, how many times will it ring in three hours?',
     'It will ring six times.'),
    ('The field guide marked a narrow path through the ferns. It led to a spring at the edge of a clearing.',
     'Where did the path through the ferns lead?', 'It led to a spring at the edge of a clearing.'),
    ('To compare two fractions, first express them with a common denominator.',
     'Which is larger, one third or two fifths?', 'Two fifths is larger.'),
    ('A map on the wall showed two bridges, a railway station and a long canal.',
     'List the three kinds of landmarks on the map in alphabetical order.', 'Bridges, canal, railway station.'),
    ('A courier must deliver a package to Pine Street by noon. The office closes at one.',
     'At what time does the office close?', 'The office closes at one.'),
    ('The following function returns the second element of a list.\n\ndef second(items):\n    return items[1]\n',
     'What does second([3, 5, 7]) return?', 'It returns 5.')]
GENERATION=['The library bell rang at noon, and the last visitor',
            'Which ocean borders Peru? Answer with the name only.', 'Name one other country on that ocean.']
def inputs(tok,chat):
    for text,question,answer in CASES:
        if not chat:
            ids=np.array(tok.encode(text,add_special_tokens=False),dtype='<i4')
            mask=np.ones(len(ids),bool)
        else:
            d=render(tok,[dict(role='user',content=text+'\n'+question),dict(role='assistant',content=answer)])
            ids,mask=d.ids.astype('<i4'),d.assistant
        if not mask[1:].any():raise ValueError('empty verification item')
        yield ids,mask

def token_hash(ids,mask):
    return hashlib.sha256(ids.tobytes()+mask.tobytes()).hexdigest()

def tokenizer(folder):
    return AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)

def make_teacher(key,path,out):
    tok=tokenizer(path)
    rows=[]
    with TorchSession(path,'cpu-bf16') as base:
        for x,m in inputs(tok,key.endswith('Instruct')):
            logits=base.run(x[None,:],True,1)[0]
            rows.append(dict(input=token_hash(x,m),top=logits.argmax(-1).tolist()))
    atomic(out,dict(key=key,source=sha(path/'model.safetensors'),backend='cpu-bf16',cases=ident(CASES),rows=rows))

def generation(engine,tok,chat,steps=24):
    turns=[]
    out=[]
    for msg in (GENERATION[1:] if chat else GENERATION[:1]):
        if chat:
            turns.append(dict(role='user',content=msg))
            ids=prompt(tok,turns)
        else:ids=tok.encode(msg,add_special_tokens=False)
        y=int(engine.run(np.array([ids],dtype='<i4'),True,0)[0])
        predicted=[]
        for i in range(steps):
            predicted.append(y)
            if y==tok.eos_token_id or i+1==steps:break
            y=int(engine.run(np.array([[y]],dtype='<i4'),False,0)[0])
        ans=tok.decode(predicted,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        turns.append(dict(role='assistant',content=ans))
        out.append(dict(input=ident(ids),generated=len(predicted),eos=predicted[-1]==tok.eos_token_id,
                        sha256=ident(predicted),characters=len(ans)))
        print('turn',len(out),repr(ans[:220]),flush=True)
    return out

def checksums(root):
    seen=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        if not re.fullmatch(r'[0-9a-f]{64}  [A-Za-z0-9_.-]+',line):raise ValueError('malformed hash manifest')
        want,filename=line.split('  ')
        p=root/filename
        if filename in seen or not p.is_file() or sha(p)!=want:raise ValueError('changed file '+filename)
        seen.add(filename)
    if not {'verification.json','packed.safetensors','walshlm.json','LICENSE','README.md','model.gguf',
            'tokenizer.json','config.json','generation_config.json'}<=seen:raise ValueError('missing files')
    return seen

def check(folder,backend,exe,steps=24):
    folder=Path(folder)
    if backend not in ('triton','decoded','cpu-reference','ggml-cpu','ggml-hip'):raise ValueError(backend)
    checksums(folder)
    ref=read(folder/'verification.json')
    meta=read(folder/'walshlm.json')
    key=ref['key']
    chat=key.endswith('Instruct')
    if ref['cases']!=ident(CASES) or meta['provenance']['key']!=key:raise ValueError('fixture')
    tok=tokenizer(folder)
    reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        log=Path(tmp)/'events.log'
        ggml=backend.startswith('ggml')
        if ggml:
            if backend=='ggml-hip' and len(os.environ['ROCR_VISIBLE_DEVICES'].split(','))!=1:
                raise ValueError('select one GPU')
            engine=Worker(exe,folder/'model.gguf',log,ngl=99 if backend=='ggml-hip' else 0,ctx=512,threads=3,verify=True)
        elif backend=='decoded':
            from walshlm.loader import load
            class Decoded(TorchSession):
                def __init__(self):
                    self.engine=load(folder,'decoded','cpu')
                    self.device='cpu'
                    self.past=None
                    self.torch=torch
            engine=Decoded()
        else:engine=TorchSession(folder,backend)
        with engine:
            for (x,m),item in zip(inputs(tok,chat),ref['rows'],strict=True):
                if item['input']!=token_hash(x,m):raise ValueError('tokenizer changed')
                y=torch.tensor(engine.run(x[None,:],True,1)[0])
                # The teacher's top token is sufficient for the three common-prefix metrics.
                if len(item['top'])!=len(x):raise ValueError('teacher length')
                teacher=torch.zeros_like(y)
                teacher[torch.arange(len(x)),item['top']]=1.
                record=score(y,teacher,torch.tensor(x,dtype=torch.long),torch.tensor(m))
                reports.append(dict(input=item['input'],stats=record.tolist(),top=ident(y.argmax(-1).tolist())))
            generated=generation(engine,tok,chat,steps)
        buffers=weights(log,read(folder/'config.json')['num_hidden_layers'],int(backend=='ggml-hip')) if ggml else {}
    summary=summarize([r['stats'] for r in reports])
    return dict(key=key,mode=meta['mode'],checksums=sha(folder/'SHA256SUMS'),backend=backend,steps=steps,
                cases=reports,total=summary,generated=generated,buffers=buffers,script=sha(__file__))

def replay(folder,backend,out,exe=None):
    if os.environ.get('HF_HUB_OFFLINE')!='1':raise RuntimeError('set HF_HUB_OFFLINE=1')
    torch.set_num_threads(2)
    result=check(Path(folder),backend,exe)
    dest=Path(out)
    if dest.exists() and read(dest)!=result:raise ValueError('replay differs')
    atomic(dest,result)
    print(backend,result['total'],ident(result),flush=True)

if __name__=='__main__':replay(*sys.argv[1:])
