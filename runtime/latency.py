"""Token-synchronous benchmarking primitives. Both integrations consume the same token IDs."""
import hashlib,os,time
from pathlib import Path
import numpy as np
from .client import Worker

LENGTHS=(32,512,2048,4096)
BATCHES=(1,4)
STEPS=128

def prompts(tokenizer,chat,n,batch):
    from walshlm.chat import prompt
    ids=[]
    for i in range(batch):
        # Pre-tokenized template prefix and suffix remain intact at every tested length.
        unit=tokenizer.encode(' A blue boat crossed the inlet while a red kite flew over the beach.',add_special_tokens=False)
        if chat:
            messages=[dict(role='user',content='Read this.'),dict(role='assistant',content='OK.'),
                      dict(role='user',content=f'What color is boat {i}?')]
            # Locate the final user content without hard-coding the role delimiters.
            if n==32:
                messages=[dict(role='system',content=''),dict(role='user',content=str(i+1))]
            a=prompt(tokenizer,messages)
            right=prompt(tokenizer,[*messages[:-1],dict(role='user',content='Z')])
            pos=next(j for j,(u,v) in enumerate(zip(a,right)) if u!=v)
        else:
            a=tokenizer.encode(f'Log entry {i+1}. The harbor master wrote',add_special_tokens=False)
            pos=len(a)
        if len(a)>n:raise ValueError('prompt prefix too long')
        k=n-len(a)
        prefix=(unit*(k//len(unit)+1))[:k]
        ids.append(a[:pos]+prefix+a[pos:])
    x=np.asarray(ids,dtype='<i4')
    if x.shape!=(batch,n):raise ValueError('prompt length')
    return x

def distribute(model):
    """Split Llama layers once. Share the moved position tensors within a forward."""
    import torch
    if torch.cuda.device_count()!=2:raise ValueError('two GPUs required')
    middle=len(model.model.layers)//2
    state={}
    def first(_,args,kwargs):
        def move(x):
            if torch.is_tensor(x):return x.to('cuda:1')
            if isinstance(x,tuple):return tuple(move(v) for v in x)
            return x
        state.clear()
        for k in ('attention_mask','position_ids','cache_position','position_embeddings'):
            if k in kwargs:state[k]=move(kwargs[k])
        return (args[0].to('cuda:1'),*args[1:]),dict(kwargs,**state)
    def later(_,args,kwargs):
        return args,dict(kwargs,**state)
    for i,layer in enumerate(model.model.layers):
        if i<middle:layer.to('cuda:0')
        else:
            layer.to('cuda:1')
            layer.register_forward_pre_hook(first if i==middle else later,with_kwargs=True)
    for layer in (model.model.norm,model.model.embed_tokens,model.model.rotary_emb,model.lm_head):
        layer.to('cuda:0')
    def back(_,args):
        state.clear()
        return (args[0].to('cuda:0'),*args[1:])
    model.model.norm.register_forward_pre_hook(back)
    return model

class TorchSession:
    def __init__(self,path,backend,shard=False,version=3):
        import torch
        from walshlm.loader import load
        from transformers import AutoModelForCausalLM
        self.torch=torch
        self.devices=range(2 if shard else 1)
        self.device='cpu' if backend in ('cpu-reference','cpu-bf16') else 'cuda:0'
        if shard and self.device=='cpu':raise ValueError('sharding on CPU')
        self.past=None
        tic=time.perf_counter()
        if backend in ('bf16','cpu-bf16'):
            engine=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                     attn_implementation='sdpa').eval()
        elif backend in ('triton','cpu-reference'):
            engine=load(path,backend,'cpu' if self.device=='cpu' else 'cuda:0',version=version) if not shard else self._shard_source(path,version)
        else:raise ValueError('unsupported benchmark mode')
        self.engine=distribute(engine) if shard else engine.to(self.device)
        self.sync()
        self.load_time=time.perf_counter()-tic
        if backend in ('triton','cpu-reference'):
            packed=[m for m in engine.modules() if type(m).__name__=='PackedLinear']
            if len(packed)!=engine.config.num_hidden_layers*7 or any(m.backend!=backend for m in packed):
                raise ValueError('packed backend unavailable')
        if self.engine.model.embed_tokens.weight.data_ptr()!=self.engine.lm_head.weight.data_ptr():
            raise ValueError('unshared embeddings')
    @staticmethod
    def _shard_source(path,version):
        from walshlm.loader import load
        # CPU packed modules hold raw bytes. Only their placement selects execution.
        return load(path,'cpu-reference','cpu',version)
    def sync(self):
        if self.device!='cpu':
            for i in self.devices:self.torch.cuda.synchronize(i)
    def run(self,ids,reset=True,op=0):
        torch=self.torch
        with torch.inference_mode():
            if reset:self.past=None
            x=torch.tensor(ids,dtype=torch.long,device=self.device)
            # Like the ggml client, accept one unbatched sequence on cache updates.
            if x.ndim==1:x=x.unsqueeze(0)
            if x.ndim!=2 or not x.numel():raise ValueError('invalid token batch')
            result=self.engine(input_ids=x,past_key_values=self.past,use_cache=True,logits_to_keep=0 if op==1 else 1)
            self.past=result.past_key_values
            if op==0:return result.logits[:,-1].argmax(-1).cpu().numpy().astype('<i4')
            if op in (1,2):return result.logits.float().cpu().numpy()
            raise ValueError('operation')
    def __enter__(self):return self
    def __exit__(self,*args):self.past=None

def run(session,ids,count=STEPS,eos=()):
    if count<2 or (len(ids)>1 and eos):raise ValueError('fixed length for batches')
    tic=time.perf_counter_ns()
    y=session.run(ids,True,0)
    first=time.perf_counter_ns()
    generated=[y]
    times=[first]
    for j in range(1,count):
        if eos and int(y[0]) in eos:break
        y=session.run(y[:,None],False,0)
        times.append(time.perf_counter_ns())
        generated.append(y)
    batch,n=ids.shape
    ms=np.diff(times)*1.e-6
    tokens=np.asarray(generated,dtype='<i4')
    if tokens.shape!=(len(times),batch):raise ValueError('lost sequence')
    elapsed=(times[-1]-tic)*1.e-9
    return dict(prompt=n,batch=batch,generated=len(times),first_ms=(first-tic)*1.e-6,
        prefill_tps=batch*n*1.e9/(first-tic),decode_tps=batch*len(ms)*1000/ms.sum() if len(ms) else None,
        median_ms=float(np.median(ms)) if len(ms) else None,p95_ms=float(np.percentile(ms,95)) if len(ms) else None,
        seconds=elapsed,step_ms=ms.tolist(),stopped=bool(int(y[0]) in eos),
        input_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),output_sha256=hashlib.sha256(tokens.tobytes()).hexdigest())

