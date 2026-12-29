"""Offline safe-tensor inference. Use repeated --chat options for a conversation."""
from pathlib import Path
import argparse,sys
import torch
from transformers import AutoTokenizer,GenerationConfig
from .loader import load

@torch.inference_mode()
def respond(model,tok,inputs,max_tokens):
    if not inputs or len(inputs)+max_tokens>model.config.max_position_embeddings:
        raise ValueError('empty prompt or context limit exceeded')
    x=torch.tensor([inputs],dtype=torch.long,device=model.device)
    config=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=max_tokens,use_cache=True,
        bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id)
    out=model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=config)
    answer=out[0,len(inputs):].tolist()
    if answer and answer[-1]==tok.eos_token_id:answer.pop()
    return tok.decode(answer,skip_special_tokens=False,clean_up_tokenization_spaces=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--backend',choices=['cpu-reference','decoded','triton'],default='cpu-reference')
    parser.add_argument('--device',choices=['cpu','cuda'],default=None)
    parser.add_argument('--new-tokens',type=int,default=128)
    parser.add_argument('--kernel',type=int,choices=[0,1,2,3],default=3)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prompt')
    group.add_argument('--chat',action='append')
    args=parser.parse_args()
    if args.new_tokens<1:parser.error('expected a positive token budget')
    device=args.device or ('cuda' if args.backend=='triton' else 'cpu')
    model=load(args.folder,args.backend,device,version=args.kernel)
    tok=AutoTokenizer.from_pretrained(args.folder,local_files_only=True,trust_remote_code=False)
    modules=[layer for layer in model.modules() if layer.__class__.__name__=='PackedLinear']
    expected=0 if args.backend=='decoded' else 7*model.config.num_hidden_layers
    if len(modules)!=expected or any(layer.backend!=args.backend for layer in modules):raise ValueError('backend')
    print(f'{args.backend} on {device}, {len(modules)} packed projections',file=sys.stderr)
    if args.prompt is not None:
        print(respond(model,tok,tok.encode(args.prompt,add_special_tokens=False),args.new_tokens))
    else:
        if not tok.chat_template:parser.error('use an Instruct checkpoint with --chat')
        turns=[]
        for prompt in args.chat:
            turns.append(dict(role='user',content=prompt))
            ids=tok.apply_chat_template(turns,tokenize=True,add_generation_prompt=True)
            out=respond(model,tok,ids,args.new_tokens)
            print(out,flush=True)
            turns.append(dict(role='assistant',content=out))

if __name__=='__main__':main()
