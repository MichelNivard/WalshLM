"""Local supervisor for the registered small-model data and objective comparisons."""
from pathlib import Path
import os,json,subprocess,sys,time,fcntl,hashlib,concurrent.futures,tempfile
ROOT=Path.cwd()
STATE=ROOT/'.local'
STOP=STATE/'STOP'
LOGS=STATE/'logs'

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def valid(key,stage,count):
    d=STATE/'grid'/key/stage
    for j in range(count):
        p=d/f'{stage}-{j:02}.json'
        if not p.exists():return False
        row=read(p)
        rid=row['id']
        run=STATE/'runs'/rid
        result=ROOT/'results/dev/fitted'/key/(rid+'.json')
        artifact=STATE/'fitted'/key/rid/'packed.safetensors'
        if (digest(result)!=row['result_sha'] or digest(artifact)!=read(result)['artifact'] or
            read(run/'complete.json')['result']['file_sha']!=read(result)['artifact']):
            raise RuntimeError('invalid result '+rid)
    return True

def workers(key,stage):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if (proc/'cwd').resolve()!=ROOT:continue
            args=(proc/'cmdline').read_bytes().split(b'\0')
            if b'scripts.grid' in args and key.encode() in args and stage.encode() in args:
                yield int(proc.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue

def monitor(key,stage,log,p=None):
    prev=None
    while True:
        if p and p.poll() is not None:return p.returncode
        live=list(workers(key,stage))
        if not live and not p:return
        if not live and p:live=[p.pid]
        now=time.time()
        newest=log.stat().st_mtime if log.is_file() else 0
        recent=[]
        for f in (STATE/'runs').glob('*/heartbeat.json'):
            if f.stat().st_mtime<now-60:continue
            msg=read(f)
            if msg['pid'] in live:
                recent.append([f.parent.name,msg['unit'],msg['completed'],round(now-msg['time'])])
        status='stopping' if STOP.exists() else 'stalled' if now-newest>600 else 'active'
        record=dict(time=round(now),key=key,stage=stage,pids=live,status=status,
                    units=recent,seconds_since_log=round(now-newest))
        path=LOGS/(key+'-supervisor.json')
        with tempfile.NamedTemporaryFile(dir=LOGS,delete=False) as t:
            t.write(json.dumps(record).encode())
        os.replace(t.name,path)
        if prev!=status:print(record,flush=True)
        prev=status
        if STOP.exists() and not p:return
        time.sleep(10)

def task(device):
    role=['base','chat'][device]
    key='SmolLM2-135M'+('-Instruct' if device else '')
    with (STATE/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for stage,count in [('cross',64),('objective',16)]+([('chat',16)] if device else []):
            log=LOGS/f'{stage}-{role}.log'
            if STOP.exists():return
            if list(workers(key,stage)):monitor(key,stage,log)
            for attempt in range(3):
                if STOP.exists():return
                if valid(key,stage,count):break
                if list(workers(key,stage)):raise RuntimeError('duplicate worker')
                env=dict(os.environ,ROCR_VISIBLE_DEVICES=str(device),TOKENIZERS_PARALLELISM='false',
                         OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                         HF_HOME=str(STATE/'hf'),TRITON_CACHE_DIR=str(STATE/'triton'))
                proc=[sys.executable,'-u','-m','scripts.grid',key,stage]
                with log.open('ab') as out:
                    p=subprocess.Popen(proc,stdout=out,stderr=subprocess.STDOUT,env=env)
                    rc=monitor(key,stage,log,p)
                print(key,stage,'return',rc,flush=True)
                if rc:time.sleep(15)
            if STOP.exists():return
            if not valid(key,stage,count):raise RuntimeError('unresolved jobs '+key+' '+stage)
            print(key,stage,'verified',count,flush=True)
if __name__=='__main__':
    LOGS.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(task,[0,1]))
