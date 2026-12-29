"""Round-three replay screens and promoted recovery fits using independent 1× post-norm precursors."""
from pathlib import Path
import sys,time,gc,os,fcntl
import numpy as np
import torch
from safetensors import safe_open
from scripts.recheck import process as ordinary,plan as base_plan
from walshlm import fit,data,variants,train,dev,multilayer as ml
from walshlm.queue import atomic,read,sha,ident,Run,launch

MODES=('nv','w2','pair','w4')
OPTIONS=((1,0.),(3,0.),(3,.1))
def plan(key,mode,window,kl,seed=1729,precursor=None,depth=None):
    if (window,kl) not in OPTIONS or mode not in MODES:raise ValueError('recovery treatment')
    recipe=dict(mode=mode,a=1,b=1,mix=1.,seed=seed)
    if not precursor:
        if seed!=1729 or '135M' not in key:raise ValueError('need precursor')
        precursor=read(Path('.local/grid')/key/'cross'/f'cross-{4+MODES.index(mode):02}.json')['id']
    cfg=base_plan(key,recipe)
    prefix=Path('.local/fitted')/key/precursor
    cfg.update(job='multilayer',precursor=precursor,window=window,kl=kl,sweep='forward',nonlinear=True)
    cfg['dependencies']+=['walshlm/streamed.py',str(prefix/'walshlm.json'),str(prefix/'packed.safetensors')]
    if depth:cfg['layers']=depth
    return cfg

@torch.no_grad()
def screen(key,modes=MODES):
    if '135M' not in key:raise ValueError('small replay')
    cal=data.calibration(key,1729,8192)
    raw=data.development(key)
    valid=variants.take((raw[j] for j in np.random.default_rng(576).permutation(len(raw))),8192)
    clean=ml.load_teacher(plan(key,'nv',1,0.))
    t,v=[ml.Teacher(clean,x) for x in (cal,valid)]
    table=fit.table('cuda')
    records=[]
    spec=dict(key=key,inputs=[train.tensor_digest(ref.tokens) for ref in (t,v)],
        model=sha(Path('.local/models')/key/'model.safetensors'),code={p:sha(p) for p in [
            'walshlm/multilayer.py','scripts/multilayer.py','walshlm/train.py','walshlm/codec.py',
            'walshlm/fit.py','walshlm/model.py','walshlm/selector_index.py']})
    for mode in modes:
        conf=plan(key,mode,1,0.)
        prefix,m,search,index=ml.load_student(conf)
        root=Path('.local/multi-screen')/ident(dict(spec,mode=mode,precursor=conf['precursor']))
        train_x,dev_x=t.states[0],v.states[0]
        with safe_open(prefix/'packed.safetensors',framework='pt',device='cpu') as seed:
            for i in range(t.n):
                if i in (0,t.n//2,t.n-1):
                    old=ml.payload(seed,i)
                    for window,kl in OPTIONS:
                        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                        dest=root/f'{i}-{window}-{kl}.json'
                        if not dest.exists():
                            cfg=dict(conf,window=window,kl=kl)
                            torch.cuda.reset_peak_memory_stats()
                            # Common outcome at three layers and on the true frozen suffix for every arm.
                            def evaluate(x,ref):
                                z,p=ml.objective(m,ref,i,x,3,.1)
                                return [*p.tolist(),float(z)]
                            before=[evaluate(x,ref) for x,ref in [(train_x,t),(dev_x,v)]]
                            torch.cuda.synchronize()
                            start=time.monotonic()
                            parts=dict(old)
                            trial=ml.step(m,t,train_x,i,cfg,parts,table,search,index)
                            torch.cuda.synchronize()
                            seconds=time.monotonic()-start
                            after=[evaluate(x,ref) for x,ref in [(train_x,t),(dev_x,v)]]
                            # Require replay of the committed bytes to yield the same held-out vectors.
                            ml.restore(m,parts,mode)
                            if evaluate(dev_x,v)!=after[1]:raise ValueError('recovery round trip')
                            ml.restore(m,old,mode)
                            if evaluate(dev_x,v)!=before[1]:raise ValueError('failed rollback')
                            record=dict(mode=mode,layer=i,window=window,kl=kl,training=trial,seconds=seconds,
                                before=before,after=after,peak=torch.cuda.max_memory_allocated(),prefix=conf['precursor'])
                            atomic(dest,record)
                        result=read(dest)
                        print(key,mode,i,window,kl,result['training']['accepted'],result['after'][1],flush=True)
                        records.append(result)
                train_x=ml.block(m,i,train_x,t.batch)
                dev_x=ml.block(m,i,dev_x,v.batch)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    if tuple(modes)==MODES:
        if len(records)!=36:raise ValueError('coverage')
        atomic(Path('results')/('multi-screen-'+key+'.json'),dict(spec=spec,records=records))

def process(key,stage,j,recipe,precursor=None):
    dest=Path('.local/grid')/key/stage/(stage+f'-{j:03}.json')
    start=time.time()
    cfg=plan(key,**recipe,precursor=precursor)
    r=launch(cfg)
    rid=r.path.name
    file=Path('results/dev/fitted')/key/(rid+'.json')
    print('start',key,stage,j,rid,recipe,flush=True)
    if dest.exists():
        rec=read(dest)
        if rec['id']!=rid or rec['recipe']!=recipe or rec['result_sha']!=sha(file):raise ValueError('configuration')
        r.verify(True)
        if sha(Path('.local/fitted')/key/rid/'packed.safetensors')!=read(file)['artifact']:raise ValueError('artifact')
        return rid
    r.execute()
    r.verify(True)
    gc.collect()
    torch.cuda.empty_cache()
    if 'layers' in cfg:return rid
    dev.run(key,[rid],experiment='fitted')
    d=read(file)
    atomic(dest,dict(id=rid,recipe=recipe,start=start,finish=time.time(),result_sha=sha(file),
        primary=d['primary'],total=d['total']))
    print('scored',stage,j,rid,d['primary'],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return rid

def main(stage,keys):
    if stage not in ('probe','screen','fit'):raise ValueError(stage)
    with Path('.local/multilayer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key in keys:
            if key not in ('SmolLM2-135M','SmolLM2-135M-Instruct'):raise ValueError(key)
            if stage=='probe':
                process(key,'r3-check',0,dict(mode='pair',window=3,kl=.1,depth=1))
                process(key,'r3-check',1,dict(mode='nv',window=3,kl=.1,depth=1))
            else:screen(key)
        if stage!='fit':return
        for key in keys:
            want=16 if key.endswith('Instruct') else 8
            while len(list((Path('.local/grid')/key/'r2').glob('r2-*.json')))<want:
                if Path('.local/STOP').exists():return
                time.sleep(20)
        for j,(w,k) in enumerate(OPTIONS):
            for i,mode in enumerate(MODES):
                for key in keys:
                    if Path('.local/STOP').exists():return
                    process(key,'r3',j*len(MODES)+i,dict(mode=mode,window=w,kl=k))

if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
