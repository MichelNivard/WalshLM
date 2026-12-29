"""Print or execute the ordered study stages. A rerun gets new timing and search identities."""
from pathlib import Path
import argparse,os,sys,subprocess,shlex,json,time,fcntl
from scripts.follow import SMALL,BIG

KEYS=SMALL+BIG
PHASES=('download','data','small-search','small-grid','small-research','large-search','large-grid','ranges')
def index_search(key):
    found=[]
    for f in Path('.local/runs').glob('*/complete.json'):
        cfg=json.loads((f.parent/'spec.json').read_bytes())['config']
        if cfg.get('checkpoint')==key and cfg['job']=='shortlist' and cfg['left']==256 and cfg['keep']==128:
            found.append(f.parent.name)
    if len(found)!=1:raise ValueError(('expected one completed search',key,len(found)))
    subprocess.run([sys.executable,'-u','-m','scripts.index_scans',*found],check=True)

def tasks(phase):
    if phase=='download':
        yield 'pin','fetch'
        yield 'inspect_model',*KEYS
        yield 'materials','fetch'
        yield 'evaluation.auxiliary',
        yield 'evaluation.setup',
        yield 'judge_input','fetch'
    elif phase=='data':
        yield 'materials','verify'
        for base,chat in (SMALL,BIG):
            yield 'base_data',base
            yield 'chat_data',chat
        yield 'more_data',*SMALL
        yield 'teacher_calibration',SMALL[1]
        yield 'evaluation.extra_check',
        yield 'clean_chat',SMALL[1],BIG[1]
        yield 'evaluation.extra_check','--clean'
        yield 'aux_draws',*SMALL
        yield 'aux_validate',*SMALL
        yield 'evaluation.preflight',
    elif phase in ('small-search','large-search'):
        small=phase=='small-search'
        for key in SMALL if small else BIG:
            yield 'profile_search',key
            if small:
                for k in ('screen','seedlm'):
                    yield 'walshlm.queue','launch',f'configs/{k}-{key}.json'
            elif key==BIG[0]:yield 'large_search',key,'launch'
            else:yield 'coalesce',key
            yield 'study','index',key,'--execute'
            yield 'initial',key,*(() if small else ('nv',))
            yield 'walshlm.dev',key,*(() if small else ('bf16','nv'))
    elif phase=='small-grid':
        for key in SMALL:
            yield 'diagnose',key
            for stage in ['cross','objective']+(['chat'] if key.endswith('Instruct') else []):
                yield 'grid',key,stage
        # Reconstruct the historical exclusion list from the actual IDs of this run.
        yield 'recheck',
        yield 'trajectory',*SMALL,'--execute'
    elif phase=='small-research':
        yield 'feature_cache',*SMALL
        yield 'round1',*SMALL
        yield 'bases',*SMALL
        yield 'vectors',*SMALL
        for key in SMALL:yield 'adaptive',key,'r1'
        yield 'horizon',*SMALL
        yield 'research',*SMALL
        yield 'allocate',*SMALL
        yield 'draw_check',
        yield 'short_draws','plan'
        yield 'short_draws','execute'
        yield 'multilayer','screen',*SMALL
        yield 'gradient_screen',
        yield 'multilayer','fit',*SMALL
        yield 'low_rate',
        yield 'link_scores',*SMALL
    elif phase=='large-grid':
        yield 'anchors',*BIG
        yield 'promote',*BIG
        yield 'replicate','short',*BIG
        yield 'link_scores',*BIG
    elif phase=='ranges':
        for task in ('tails','wide_check','wide_gpu','variable','page_gpu'):yield task,*KEYS
        yield 'test_ranges','cuda'
        yield 'offload_score','cuda'
        for design in ('wide','page'):
            for keys in (SMALL,BIG):yield 'wide_fit',design,*keys
        for task in ('range_report','range_census'):yield task,*KEYS
        for task in ('census','measure'):yield 'intervention',task,*BIG
    else:raise ValueError(phase)

def command(row):
    module,*args=row
    return ['-u','-m',module if '.' in module else 'scripts.'+module,*args]

def environment(module):
    env=dict(os.environ,TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1')
    if module=='evaluation.preflight':
        env.update(NLTK_DATA=str(Path('.local/nltk').resolve()),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
            PYTHONPATH=os.pathsep.join(str(Path('.local',p).resolve()) for p in ('reference','eval-packages','conversion')))
    return env

def run(phase,execute=False,start=0):
    plan=list(tasks(phase))
    if not 0<=start<len(plan):raise ValueError('step')
    if execute:
        if not Path('.local/rerun.json').is_file():raise ValueError('use a separate study checkout')
        if phase!='download' and os.environ.get('ROCR_VISIBLE_DEVICES') not in ('0','1'):
            raise ValueError('select one discrete GPU')
        log=Path('.local/logs')
        log.mkdir(exist_ok=True,parents=True)
        guard=(log/(phase+'.lock')).open('a')
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i,row in enumerate(plan):
        if i<start:continue
        cmd=command(row)
        print(phase,i,shlex.join(['python',*cmd]),flush=True)
        if not execute:continue
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        with (log/(phase+'.jsonl')).open('a') as f:
            def write(state):
                f.write(json.dumps(dict(step=i,command=cmd,time=time.time(),state=state))+'\n')
                f.flush()
                os.fsync(f.fileno())
            write('start')
            try:subprocess.run([sys.executable,*cmd],check=True,env=environment(cmd[2]))
            except BaseException:
                write('interrupted')
                raise
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            write('complete')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=(*PHASES,'index','plan'))
    p.add_argument('key',nargs='?',choices=KEYS)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--start',type=int,default=0)
    args=p.parse_args()
    if args.phase=='index' and args.key and args.execute:index_search(args.key)
    elif args.phase=='plan':
        for phase in PHASES:run(phase)
    else:run(args.phase,args.execute,args.start)
