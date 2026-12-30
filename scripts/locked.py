"""Run or resume the committed test matrix on the two local GPUs. Does not publish anything."""
from pathlib import Path
import argparse,fcntl,os,sys,subprocess,shlex,json,time
from scripts.study import environment

KEYS=tuple('SmolLM2-'+s+v for s in ('135M','1.7B') for v in ('','-Instruct'))
PHASES=('quality','core','chat','exports','deployed','judge','intervals','timing','tables')
ROOT=Path('.local/locked')
STOP=Path('.local/STOP')

def plan(phase):
    def stage(task,cards=('0','1')):
        yield cards,('evaluation.campaign',task)
        yield (),('evaluation.campaign',task,'--verify')
    if phase in ('quality','core','chat','deployed'):
        yield from stage(phase)
    elif phase=='exports':
        yield (),('runtime.bundle',*KEYS)
        yield (),('scripts.storage',)
        yield (),('scripts.controls','record')
        yield (),('release.checks','teacher')
        yield (),('release.fixture',)
    elif phase=='judge':
        # The independent 7B judge uses a single card and all CPU staging capacity.
        yield ('1',),('scripts.temperatures','card2','scripts.judge_probe')
        for task in ('judge','rewrite_review'):yield from stage(task,('1',))
    elif phase=='intervals':
        for key in KEYS:yield (),('evaluation.interval_run',key)
    elif phase=='timing':
        for opts in [(),('--verify',)]:
            yield ('0,1',),('runtime.measure','deployment',*KEYS,*opts)
    elif phase=='tables':
        for module in ('scripts.quality_tables','scripts.task_tables','scripts.chat_tables','scripts.transfer_report',
                       'scripts.deployment_tables'):
            for opts in [(),('--verify',)]:yield (),(module,*opts)
        reports=[scope+'-'+k for k in KEYS for scope in ('development','deployment')]
        yield (),('runtime.traces','--export',*reports)
        yield (),('runtime.traces',*reports)
        yield (),('scripts.performance',*KEYS)
    else:raise ValueError(phase)

def guard():
    from evaluation.freeze import FROZEN,same,committed
    committed(FROZEN)
    d=json.loads(FROZEN.read_bytes())
    if set(d['boards'])!=set(KEYS) or d['release_seed']!=1729:raise ValueError('incomplete panel')
    same('',d['policy'])
    for k,b in d['boards'].items():
        p=Path('results/choices')/(k+'.json')
        committed(p)
        same(k,{str(p):b['decision']})
    if STOP.exists():raise RuntimeError('stop requested')

def attention(phase):
    # Set before PyTorch is imported in the worker. Use ordinary SDPA for the primary tests.
    if phase not in PHASES:raise ValueError(phase)
    return '1' if phase in ('deployed','timing') else '0'

def invoke(phase,i,devices,args,execute):
    task=[sys.executable,'-u','-m',*args]
    print(phase,i,list(devices) or ['controller'],shlex.join(['python',*task[1:]]),flush=True)
    if not execute:return
    guard()
    procs=[]
    for device in devices or ('',):
        env=environment('evaluation.preflight')
        env.update(ROCR_VISIBLE_DEVICES=device,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
            TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=attention(phase),
            TRITON_CACHE_DIR=str(Path('.local/triton').resolve()),HF_HOME=str(Path('.local/hf').resolve()))
        who=device.replace(',','-') or 'host'
        path=ROOT/f'{phase}-{i}-{who}.log'
        with path.open('a') as log:
            print(int(time.time()),'begin',args,'AOTriton',attention(phase),file=log,flush=True)
            p=subprocess.Popen(task,env=env,stdout=log,stderr=subprocess.STDOUT)
        procs.append((p,path))
    # A peer can finish an in-progress receipt even when one worker returns an error.
    failed=[]
    for p,path in procs:
        result=p.wait()
        with path.open('a') as f:print(int(time.time()),'exit',result,file=f)
        if result:failed.append((result,str(path)))
    if failed:raise RuntimeError(failed)
    if STOP.exists():raise RuntimeError('stop requested')

def run(phases,execute):
    if execute:
        ROOT.mkdir(exist_ok=True,parents=True)
        guard()
        lock=(ROOT/'controller.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for phase in phases:
        for i,(devices,args) in enumerate(plan(phase)):invoke(phase,i,devices,args,execute)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phases',nargs='*')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if any(v not in PHASES for v in a.phases):p.error('choose from '+', '.join(PHASES))
    run(a.phases or PHASES,a.execute)
