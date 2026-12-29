"""Private archive regression. Run from repository root with .venv-pilot."""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
import torch.nn.functional as F

ROOT=Path.cwd()
EXPERIMENT=Path(os.environ.get("STUDY",ROOT/".local/work/SmolLM2-calibration-study"))/"experiment"
sys.path.insert(0,str(EXPERIMENT))
os.chdir(EXPERIMENT)
from grid_recipes import load_grid as recipe
from grid_stats import schedule
import nv

def original(x):
    x=x.reshape(-1,16).astype('f')
    a=abs(x).max(1)
    g=np.float32(a.max()/(448.*6.) if a.max()>0 else 1.)
    s=(nv.fp8[nv.rne((a/np.float32(6.))/g,nv.fp8)]*g)[:,None]
    u=np.divide(abs(x),s,out=np.zeros_like(x),where=s!=0)
    return torch.from_numpy(np.copysign(nv.fp4[nv.rne(u,nv.fp4)]*s,x)).bfloat16()

@torch.inference_mode()
def replay(device):
    torch.set_num_threads(1)
    data={'device':device,'torch':torch.__version__,'attention':'sdpa','tables':{},'rows':[]}
    for path in sorted(Path().glob('*.csv')):
        if not (Path('recorded')/path).exists(): continue
        assert path.read_bytes()==(Path('recorded')/path).read_bytes(),path
        data['tables'][path.name]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(path.read_bytes().splitlines())-1)
    assert len(data['tables'])>=5
    idx,panels=schedule()
    p=panels['pooled'][0]
    off=int(idx[p])*1024
    ids=torch.from_numpy(np.load('tokens.npy')[off:off+1024]).long()[None].to(device)
    model=AutoModelForCausalLM.from_pretrained('source',torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True).eval().to(device)
    for tag in ('bf16','nv','gtr16','gar16','gtn16','gan16'):
        if tag=='nv':
            count=0
            for key, param in model.named_parameters():
                if key.endswith('_proj.weight'):
                    param.copy_(original(param.cpu().float().numpy()).reshape_as(param))
                    count+=1
            assert count==210
        elif tag!='bf16':
            count=0
            for name,_,bits in recipe.projections(tag,'source'):
                param=model.get_parameter(name)
                param.copy_(torch.from_numpy(bits).view(torch.bfloat16).reshape_as(param))
                count+=1
            assert count==210
        logits=model(input_ids=ids,use_cache=False).logits[0,:-1].float()
        win=logits.argmax(-1).cpu().numpy()
        if tag=='bf16': teacher=win
        nll=F.cross_entropy(logits,ids[0,1:],reduction='none').double().cpu().numpy()
        gold=ids[0,1:].cpu().numpy()
        ref=np.load(f'recorded/picks/full_{tag}_{p:02}.npz')
        losses=np.load(f'recorded/scores/full_{tag}_{p:02}.npy')
        row=dict(tag=tag,offset=off,n=len(win),perplexity=float(np.exp(nll.mean())),
                 agree=int((win==teacher).sum()),correct=int((win==gold).sum()),
                 agreement_pct=100*float((win==teacher).mean()),accuracy_pct=100*float((win==gold).mean()),
                 mismatches=int((win!=ref['winner']).sum()),hit_changes=int(((win==gold)!=ref['correct']).sum()),
                 max_abs_loss_delta=float(abs(nll-losses).max()),mean_loss_delta=float((nll-losses).mean()),
                 nll_allclose=bool(np.allclose(nll,losses,atol=1e-6,rtol=1e-6)))
        print(row,flush=True)
        data['rows'].append(row)
        del logits
    out=ROOT/'results'/('replay-'+device.replace(':','-')+'.json')
    out.with_suffix('.tmp').write_text(json.dumps(data,indent=2)+'\n')
    out.with_suffix('.tmp').replace(out)

if __name__=='__main__': replay(sys.argv[1] if len(sys.argv)>1 else 'cpu')
