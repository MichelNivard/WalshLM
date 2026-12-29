"""Self-contained reference integration smoke test. No network, datasets or model checkout."""
from pathlib import Path
import tempfile,shutil
import torch,numpy as np
from transformers import LlamaConfig,LlamaForCausalLM
from . import codec,model,loader,page
from .queue import sha

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    rng=np.random.default_rng(576)
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        src=tmp/'source'
        config=LlamaConfig(vocab_size=96,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
             num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True,max_position_embeddings=128,
             bos_token_id=1,eos_token_id=2,pad_token_id=2)
        original=LlamaForCausalLM(config).bfloat16().eval()
        original.save_pretrained(src,safe_serialization=True,max_shard_size='64KB')
        if not (src/'model.safetensors.index.json').exists():raise ValueError('sharding fixture')
        formats=['nv','w2','pair','w4','d4','d4x']+list(loader.RANGED)
        for mode in formats:
            def project(k,w):
                weights=w.float().numpy()
                ids=None if mode=='nv' else rng.integers(0,256 if mode=='d4x' else 65536,w.numel()//32)
                base=mode.split('-')[0]
                if mode in page.MODES:
                    ext=rng.integers(0,4,(w.numel()//1024,32))
                    ids=rng.integers(0,1<<page.WIDTH[(ext>0).sum(1)])
                    scale=float(np.float32(np.sqrt(np.mean(weights**2))))
                    data=weights.reshape(-1,32)/np.exp2(ext.reshape(-1,1)/3.)
                    q=codec.symbols(base,data,ids.ravel(),scale)
                    return page.pack(base,scale,ids,q,ext)
                return codec.encode(base,weights,ids)
            model.export(src,tmp/mode,mode,project,{'kind':'fixture'})
        del original
        shutil.rmtree(src)
        x=torch.tensor([[1,17,84,21,6,9,40,43]])
        for mode in formats:
            dense=loader.load(tmp/mode,'decoded','cpu')
            packed=loader.load(tmp/mode,'cpu-reference','cpu')
            if sum(hasattr(v,'payload') for v in packed.modules())!=14:raise ValueError('projection count')
            logits=packed(x,use_cache=False).logits
            torch.testing.assert_close(logits,dense(x,use_cache=False).logits,atol=0.,rtol=0.)
            pre=packed(x[:,:-1],use_cache=True)
            nxt=packed(x[:,-1:],past_key_values=pre.past_key_values,use_cache=True)
            torch.testing.assert_close(logits[:,-1],nxt.logits[:,-1],atol=.01,rtol=.01)
            z=packed.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=4,use_cache=True,do_sample=False)
            if not 8<z.shape[1]<=12 or not torch.equal(z[:,8],logits[:,-1].argmax(1)):
                raise ValueError('generation')
            print(mode,'pass',sha(tmp/mode/'packed.safetensors')[:12],flush=True)
        invalid=tmp/'pair'/'packed.safetensors'
        with invalid.open('ab') as f:f.write(b'?')
        try:loader.load(tmp/'pair','cpu-reference','cpu')
        except ValueError as exc:
            if 'integrity' not in str(exc):raise
        else:raise ValueError('corruption was accepted')
        print('12 formats, 168 projections, cached and full forwards, generation and corruption checks passed')

if __name__=='__main__':run()
