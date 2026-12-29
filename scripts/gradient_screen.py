"""Diagnostic only. Reproduce the original proposal, then change the size of the gradient."""
from pathlib import Path
import gc,sys,time,fcntl
import torch,numpy as np
from safetensors import safe_open
from scripts.multilayer import MODES,plan
from walshlm import fit,data,variants,train,codec,multilayer as ml
from walshlm.queue import atomic,read,sha,ident

STRENGTHS=(.5,.125,.03125)

def gradient(model,teacher,i,x,params):
    features=[]
    with torch.enable_grad():
        for p in params:p.requires_grad_(True)
        try:
            loss,_=ml.objective(model,teacher,i,x,3,.1,features)
            grad=torch.autograd.grad(loss,params)
            return tuple(zip(grad,features[:2],strict=True)),float(loss.detach())
        finally:
            for p in params:p.requires_grad_(False)

@torch.no_grad()
def probe(mode,model,teacher,valid,i,train_x,dev_x,parts,table,search,index,ref):
    keys=[f'model.layers.{i}.{name}.weight' for name in ml.OUTPUTS]
    params=[model.get_parameter(k) for k in keys]
    info,initial=gradient(model,teacher,i,train_x,params)
    baseline=float(ml.objective(model,valid,i,dev_x,3,.1)[0])
    if ref['training']['before']!=initial or ref['before'][1][-1]!=baseline:raise ValueError('initial loss')
    old={k:parts[k] for k in keys}
    rows=[dict(strength=0.,cal=initial,dev=baseline,changes=[0,0],seconds=0.)]
    for strength in STRENGTHS:
        start=time.monotonic()
        changes=[]
        for k,p,(g,x) in zip(keys,params,info,strict=True):
            target=teacher.model.get_parameter(k)
            prior=ml.unpack(mode,parts[k].numpy().tobytes(),p)
            h=x.float().T@x.float()/len(x)
            h.diagonal().add_(h.diagonal().mean()*.001)
            local=(prior.weight.float()-target.float())@h
            grad=g.float().clone()
            grad.mul_(strength*local.norm()/grad.norm().clamp_min(1.e-20))
            ids=None if mode=='nv' else torch.cat([search.load(j)[mode] for j in index[k]]).to(p.device)
            update=fit.sweep(target,prior,ids,h,grad,table)
            fresh=torch.from_numpy(codec.decode(mode,update.bytes(),p.shape)).float().bfloat16()
            torch.testing.assert_close(fresh,update.weight.cpu(),rtol=0.,atol=1.e-10)
            changes.append(int((prior.ids!=update.ids).sum()))
            p.copy_(fresh)
        loss=float(ml.objective(model,teacher,i,train_x,3,.1)[0])
        held=float(ml.objective(model,valid,i,dev_x,3,.1)[0])
        if not np.isfinite(loss+held):raise ValueError('nonfinite objective')
        if strength==.5 and (ref['training']['trial']!=loss or ref['training']['proposed_changes']!=changes):
            raise ValueError('original proposal differs')
        rows.append(dict(strength=strength,cal=loss,dev=held,changes=changes,seconds=time.monotonic()-start))
        ml.restore(model,old,mode)
    if baseline!=float(ml.objective(model,valid,i,dev_x,3,.1)[0]):raise ValueError('rollback')
    return dict(rows=rows,chosen=min(range(len(rows)),key=lambda j:rows[j]['cal']),layer=i,mode=mode)

@torch.no_grad()
def run(key):
    source=Path('results')/('multi-screen-'+key+'.json')
    tab=read(source)
    base={(r['mode'],r['layer']):r for r in tab['records'] if r['kl']==.1 and r['window']==3}
    if len(base)!=12:raise ValueError('coverage')
    spec=dict(key=key,reference=sha(source),code=sha(__file__),strengths=list(STRENGTHS))
    if any(sha(p)!=s for p,s in tab['spec']['code'].items()):raise ValueError('changed screen')
    root=Path('.local/gradient-screen')/ident(spec)
    raw=data.development(key)
    valid=variants.take((raw[j] for j in np.random.default_rng(576).permutation(len(raw))),8192)
    clean=ml.load_teacher(plan(key,'nv',1,0.))
    t,v=[ml.Teacher(clean,x) for x in (data.calibration(key,1729,8192),valid)]
    if [train.tensor_digest(z.tokens) for z in (t,v)]!=tab['spec']['inputs']:raise ValueError('changed panel')
    table=fit.table('cuda')
    records=[]
    for mode in MODES:
        folder,m,search,index=ml.load_student(plan(key,mode,3,.1))
        a,b=t.states[0],v.states[0]
        with safe_open(folder/'packed.safetensors',framework='pt',device='cpu') as src:
            for i in range(t.n):
                if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                if (mode,i) in base:
                    dest=root/(mode+'-'+str(i)+'.json')
                    if not dest.exists():
                        result=probe(mode,m,t,v,i,a,b,ml.payload(src,i),table,search,index,base[mode,i])
                        atomic(dest,dict(spec=ident(spec),row=result,digest=ident(result)))
                    data_row=read(dest)
                    r=data_row['row']
                    if data_row['spec']!=ident(spec) or data_row['digest']!=ident(r):raise ValueError('cache')
                    records.append(r)
                    print(key,mode,i,r['chosen'],[round(x['dev'],6) for x in r['rows']],flush=True)
                a=ml.block(m,i,a,t.batch)
                b=ml.block(m,i,b,v.batch)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    if len(records)!=12:raise ValueError('incomplete')
    atomic(Path('results')/('gradient-screen-'+key+'.json'),dict(spec=spec,records=records))

if __name__=='__main__':
    with Path('.local/gradient-screen.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in ('SmolLM2-135M','SmolLM2-135M-Instruct'):
            run(k)
            gc.collect()
            torch.cuda.empty_cache()
    print('complete gradient screen')
