"""Two independent workers pulling frozen benchmark jobs from a common disk queue."""
from pathlib import Path
import os,sys,subprocess,fcntl,time
from walshlm.queue import atomic,read,sha,ident
from evaluation.freeze import KEYS,RATES,FROZEN,gate,committed
from scripts.follow import stop

ROOT=Path('.local/evaluation')
STAGES=('quality','core','chat','deployed','judge','rewrite_review')

def work(boards,stage):
    if stage not in STAGES:raise ValueError(stage)
    jobs=[]
    # Interleave sizes and methods so independent workers can share the expensive suites.
    keys=[KEYS[i] for i in [3,2,1,0]]
    keys=[k for k in keys if k.endswith('Instruct') or stage not in ('chat','judge','rewrite_review')]
    default=['bf16','original','matched','4.5','3','2.5','strongest']
    aliases={}
    for k in keys:
        methods=boards[k]['methods']
        if not set(default)<=set(methods):raise ValueError('incomplete panel')
        seen={}
        for label in [*default,*sorted(set(methods)-set(default))]:
            f=methods[label]
            digest=f['hashes'].get('packed.safetensors',f['hashes'].get('model.safetensors'))
            if not digest:raise ValueError('artifact')
            if digest in seen and f!=methods[seen[digest]]:raise ValueError('different provenance for identical bytes')
            aliases[k,label]=seen.setdefault(digest,label)
    labels=default+sorted({k[1] for k in aliases}-set(default))
    def add(k,label='bf16',split=None):
        alias=aliases[k,label]
        ref=None
        if stage in ('quality','chat','core') and alias!=label:ref=dict(stage=stage,key=k,label=alias,split=split)
        elif stage=='quality' and label!='bf16':ref=dict(stage=stage,key=k,label='bf16',split=split)
        return dict(stage=stage,key=k,label=label,split=split),ref
    if stage=='quality':
        for label in labels:
            for k in keys:
                if (k,label) not in aliases:continue
                for split in ['main','prose' if k.endswith('Instruct') else 'continuity']:
                    jobs.append(add(k,label,split))
    elif stage in ('deployed','judge','rewrite_review'):
        jobs=[add(k) for k in keys]
    else:
        jobs=[add(k,label) for label in labels for k in keys if (k,label) in aliases]
    return jobs

def command(job):
    key,stage,label=job['key'],job['stage'],job['label']
    if stage=='quality':return ['evaluation.tokens',key,label,job['split']]
    if stage=='core':return ['evaluation.core_run',key,label]
    if stage=='chat':return ['evaluation.chat_run',key,label]
    if stage in ('judge','deployed','rewrite_review'):return ['evaluation.'+stage,key]
    raise ValueError(stage)

def outputs(job,freeze):
    key,stage,label=job['key'],job['stage'],job['label']
    base=Path('results')/stage/key
    if stage=='quality':
        p=base/'decoded'/job['split']/(label+'.json')
        row=read(p)
        if (row['method']!=label or row['spec']['freeze']!=freeze or row['spec']['split']!=job['split']
            or row['summary']['metrics']['primary']['n']<1):raise ValueError('score receipt')
        return [p]
    if stage=='core':
        root=base/label
        d=read(root/'all.json')
        if d['spec']['freeze']!=freeze or d['spec']['method']!=label:raise ValueError('core receipt')
        return [root/'all.json',*[root/(name.replace(':','-')+'.json') for name in sorted(d['tasks'])]]
    if stage=='chat':
        from evaluation.chat_run import location
        paths=[]
        for task in ('mt','rewrite','behavior'):
            for seed in ('greedy','1729','3253'):
                p=base/label/(task+'-'+seed+'.json')
                row=read(p)
                if row['spec']['freeze']!=freeze or row['spec']['method']!=label:raise ValueError('chat receipt')
                a=location(row['spec'])/task/seed/'answers.json'
                if sha(a)!=row['digest']:raise ValueError('missing private answers')
                paths.extend([p,a])
        return paths
    if stage=='rewrite_review':
        p=Path('results/review')/(key+'.json')
        row=read(p)
        if row['spec']['freeze']!=freeze or row['spec']['key']!=key:raise ValueError('review receipt')
        if set(row['models'])!=set(read(FROZEN)['boards'][key]['methods']):raise ValueError('review panel')
        return [p]
    if stage=='judge':
        d=read(Path('results/choices')/(key+'.json'))
        paths=[]
        for r in RATES:
            for other in dict.fromkeys(['bf16','original','matched',d['methods'][r]['match'],'strongest']):
                p=base/(r+'-vs-'+other+'.json')
                if read(p)['spec']['freeze']!=freeze:raise ValueError('judge receipt')
                paths.append(p)
        return paths
    from runtime.measure import deployed_models
    paths=[]
    for case in deployed_models(key):
        for backend in [case['runtime']]+(['decoded'] if case['backend']=='triton' else []):
            path=base/backend/(case['label']+'.json')
            if read(path)['spec']['shared']['freeze']!=freeze:raise ValueError('deployed receipt')
            paths.append(path)
    return paths

def copying(stage,dependency):
    return bool(dependency and (stage in ('core','chat') or
        (stage=='quality' and dependency['label']!='bf16')))

def alias(job,source,freeze):
    # Only allowed for byte-identical frozen entries including all files, teacher and run.
    from evaluation.core_run import save_result
    key,stage,label=job['key'],job['stage'],job['label']
    if (label=='bf16' or not copying(stage,source) or source['stage']!=stage or source['key']!=key or
        job['split']!=source['split'] or source['label']==label):raise ValueError('no aliasing')
    src=source['label']
    _,left,digest=gate(key,src)
    _,right,revision=gate(key,label)
    if left!=right or (digest,revision)!=(freeze,freeze):raise ValueError('alias differs')
    root=Path('results')/stage/key
    if stage=='quality':
        path=root/'decoded'/job['split']
        row=read(path/(src+'.json'))
        if (row['method']!=src or row['spec']['freeze']!=freeze or row['spec']['checkpoint']!=key or
            row['spec']['split']!=job['split'] or row['backend']!='decoded' or
            row['artifact']!=left['hashes']['packed.safetensors']):raise ValueError('source token metadata')
        save_result(path/(label+'.json'),dict(row,method=label))
    elif stage=='core':
        d=read(root/src/'all.json')
        old=ident(d['spec'])
        d['spec']['method']=label
        for task in d['tasks']:
            name=task.replace(':','-')+'.json'
            row=read(root/src/name)
            if row['spec']!=old:raise ValueError('source core metadata')
            row['spec']=ident(d['spec'])
            save_result(root/label/name,row)
        save_result(root/label/'all.json',d)
    else:
        from evaluation.chat_run import location
        for task in ('mt','rewrite','behavior'):
            for seed in ('greedy','1729','3253'):
                name=task+'-'+seed+'.json'
                row=read(root/src/name)
                old=location(row['spec'])/task/seed/'answers.json'
                if sha(old)!=row['digest']:raise ValueError('source answers')
                row['spec']['method']=label
                path=location(row['spec'])/task/seed/'answers.json'
                save_result(path,read(old))
                save_result(root/label/name,row)

def scope(freeze,stage):
    code=['campaign','freeze','tokens','inference']
    if stage in ('core','chat','deployed','judge','rewrite_review'):code+=['core','core_run','preflight']
    if stage in ('chat','deployed','judge','rewrite_review'):code+=['chat_run','auxiliary','sampling']
    if stage in ('deployed','judge','rewrite_review'):code+=[stage]
    if stage=='rewrite_review':code+=['judge']
    files=['evaluation/'+k+'.py' for k in code]+['configs/rocm.lock','walshlm/metrics.py',
        'walshlm/dev.py','walshlm/model.py','walshlm/loader.py','walshlm/codec.py','walshlm/wide.py',
        'walshlm/page.py','walshlm/variable.py','walshlm/chat.py']
    if stage in ('chat','deployed','judge','rewrite_review'):files+=['configs/chat-eval.json']
    if stage in ('judge','rewrite_review'):files+=['configs/judge.json']
    pins={k:sha(k) for k in files}
    if stage=='deployed':
        from runtime.measure import implementation
        pins.update(implementation('ggml'))
    return dict(stage=stage,freeze=freeze,files=pins)

def process(stage,verify=False):
    from evaluation.freeze import same
    committed(FROZEN)
    d=read(FROZEN)
    same('',d['policy'])
    freeze=ident(d)
    tasks=work(d['boards'],stage)
    spec=scope(freeze,stage)
    root=ROOT/stage/ident(spec)
    root.mkdir(exist_ok=True,parents=True)
    atomic(root/'plan.json',dict(spec=spec,tasks=tasks))
    gpu=os.environ.get('ROCR_VISIBLE_DEVICES')
    if not verify and gpu not in ('0','1'):raise ValueError('one study GPU')
    complete=set()
    stats={}
    def receipt(job):return root/(ident(job)+'.json')
    while len(complete)<len(tasks):
        stop()
        moved=False
        for job,dependency in tasks:
            stop()
            uid=ident(job)
            if uid in complete:continue
            if dependency and ident(dependency) not in complete:continue
            with (root/(uid+'.lock')).open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                dest=receipt(job)
                if not dest.exists():
                    if verify:raise ValueError('missing job '+str(job))
                    aliasing=copying(stage,dependency)
                    print('begin',uid,job,'alias' if aliasing else 'compute',gpu,flush=True)
                    tic=time.time()
                    if aliasing:alias(job,dependency,freeze)
                    else:
                        args=[sys.executable,'-u','-m','scripts.temperatures','card'+str(int(gpu)+1),*command(job)]
                        subprocess.run(args,check=True)
                    if scope(freeze,stage)!=spec:raise ValueError('changed campaign code')
                    files=outputs(job,freeze)
                    atomic(dest,dict(job=job,outputs={str(p):sha(p) for p in files},spec=ident(spec),
                        started=tic,ended=time.time(),gpu=int(gpu),alias=dependency['label'] if aliasing else None))
                record=read(dest)
                if record['spec']!=ident(spec) or record['job']!=job:raise ValueError('wrong receipt')
                for k,v in record['outputs'].items():
                    if sha(k)!=v:raise ValueError('changed results')
                stats[uid]=dict(**{k:record[k] for k in ('job','started','ended','gpu','alias')},
                    digests={k:v for k,v in record['outputs'].items() if k.startswith('results/')})
                complete.add(uid)
                moved=True
                print('verified',stage,len(complete),len(tasks),uid,flush=True)
        if not moved:time.sleep(15)
    out=Path('results/campaign')/(stage+'.json')
    record=dict(spec=spec,jobs=stats)
    if out.exists() and read(out)!=record:raise ValueError('changed campaign')
    atomic(out,record)

if __name__=='__main__':
    for s in sys.argv[1:]:
        if s!='--verify':process(s,'--verify' in sys.argv)
