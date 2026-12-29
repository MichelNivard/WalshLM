import os,sys,time,json
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from walshlm.screen import screen,validate

@torch.inference_mode()
def main():
    key=sys.argv[1]
    result=[]
    rng=np.random.default_rng(42)
    with safe_open('.local/models/'+key+'/model.safetensors',framework='pt') as f:
        layers=sorted(set(int(k.split('.')[2]) for k in f.keys() if k.endswith('_proj.weight')))
        for layer in (layers[0],layers[len(layers)//2],layers[-1]):
            for part in ('self_attn.q_proj','mlp.down_proj'):
                name=f'model.layers.{layer}.{part}.weight'
                w=f.get_tensor(name).float()
                rms=float(np.float32(np.sqrt(w.double().square().mean().item())))
                groups=w.reshape(-1,32)
                size=min(4096,len(groups))
                x=groups[rng.choice(len(groups),size,replace=False)].cuda()
                print(key,name,'shape',tuple(w.shape),flush=True)
                modes=['w4','pair','w2']
                if not result: validate(x[:5],rms,modes)
                for l in [256,64,16,4]:
                    choices=screen(x,rms,modes,l=l)
                    torch.cuda.synchronize()
                    t0=time.perf_counter()
                    for _ in range(3):choices=screen(x,rms,modes,l=l)
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter()-t0)/3
                    if l==256: reference=choices
                    for mode,(ids,val) in choices.items():
                        truth,best=reference[mode]
                        recall=(truth[:,:1]==ids).any(-1).float().mean().item()
                        regret=(val[:,0].sum()/best[:,0].sum()-1).item()
                        top128=(truth[:,:,None]==ids[:,None,:]).any(-1).float().mean().item()
                        result.append(dict(key=key,name=name,mode=mode,groups=len(x),selectors=l*256,
                            recall=recall,recall128=top128,regret=regret,joint_seconds=elapsed,peak=torch.cuda.max_memory_allocated()))
                    print(l,round(elapsed,4),[round(a['regret'],3) for a in result[-3:]],flush=True)
    Path('results/search-'+key+'.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
