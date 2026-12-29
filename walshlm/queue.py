"""Single-writer jobs with immutable input fingerprints and verified unit commits."""
import argparse, contextlib, fcntl, hashlib, importlib, json, os, platform
from pathlib import Path
import resource, subprocess, sys, tempfile, threading, time, traceback
from safetensors.torch import load_file, save_file

BASE=Path('.local/runs')

def canon(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(canon(value)+b'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
    syncdir(path.parent)

def syncdir(path):
    fd=os.open(path, os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def read(path):
    return json.loads(path.read_bytes())

def snapshot(cfg):
    module=cfg['job']
    if not module.isidentifier(): raise ValueError(module)
    paths=['walshlm/queue.py',f'walshlm/{module}.py','configs/rocm.lock',*cfg.get('dependencies',[])]
    return dict(config=cfg,files={n:sha(n) for n in paths},python=platform.python_version())

def ident(spec): return hashlib.sha256(canon(spec)).hexdigest()

class Run:
    def __init__(self, path):
        self.path=path
        self.spec=read(path/'spec.json')
        if ident(self.spec)!=path.name: raise ValueError('configuration hash differs')
        self.cfg=self.spec['config']
        self.done=[]
        self.started=time.monotonic()
        self.current='startup'
        self.stop=threading.Event()
    def event(self,kind,**meta):
        with (self.path/'events.jsonl').open('ab') as f:
            f.write(canon(dict(event=kind,time=time.time(),pid=os.getpid()) | meta)+b'\n')
            f.flush()
            os.fsync(f.fileno())
    def heartbeat(self):
        while True:
            atomic(self.path/'heartbeat.json',dict(time=time.time(),unit=self.current,completed=len(self.done),
                   pid=os.getpid(),max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            if self.stop.wait(10): break
    def verify(self,require_done=False):
        self.done=[]
        for i,p in enumerate(sorted(self.path.glob('u-*.json'))):
            m=read(p)
            if (m['index']!=i or m['id']!=self.path.name or p.name!=f'u-{i:08d}.json'
                or sha(p.with_suffix('.safetensors'))!=m['sha256']):
                raise RuntimeError(f'Corrupt unit {p.name}')
            self.done.append(m)
        if require_done or (self.path/'complete.json').exists():
            expected=read(self.path/'complete.json')
            if expected['manifest']!=ident(self.done): raise RuntimeError('invalid completion manifest')
        return len(self.done)
    def load(self,i=-1):
        m=self.done[i]
        p=self.path/f"u-{m['index']:08d}.safetensors"
        if sha(p)!=m['sha256']: raise ValueError('invalid unit')
        return load_file(p)
    def commit(self,name,state,**metrics):
        i=len(self.done)
        dst=self.path/f'u-{i:08d}.safetensors'
        tmp=dst.with_suffix('.pending')
        save_file({k:v.detach().contiguous().cpu() for k,v in state.items()},str(tmp))
        with open(tmp,'rb') as f: os.fsync(f.fileno())
        os.replace(tmp,dst)
        m=dict(id=self.path.name,index=i,name=name,sha256=sha(dst),metrics=metrics,
               elapsed=time.monotonic()-self.started,time=time.time())
        atomic(dst.with_suffix('.json'),m)
        self.done.append(m)
        self.event('commit',**m)
        print(name,i+1,metrics,flush=True)
    def execute(self):
        with (self.path/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if snapshot(self.cfg)!=self.spec: raise RuntimeError('dependencies changed, launch new ID')
            self.verify()
            if (self.path/'complete.json').exists(): return
            self.event('start',completed=len(self.done),revision=subprocess.check_output(
                ['git','rev-parse','HEAD'],text=True).strip(),device=os.environ.get('ROCR_VISIBLE_DEVICES'))
            t=threading.Thread(target=self.heartbeat,daemon=True)
            t.start()
            try:
                metrics=importlib.import_module('walshlm.'+self.cfg['job']).work(self)
                self.verify()
                atomic(self.path/'complete.json',dict(manifest=ident(self.done),result=metrics,time=time.time()))
                self.event('complete',units=len(self.done))
            except BaseException:
                self.event('error',detail=traceback.format_exc())
                raise
            finally:
                self.stop.set()
                t.join()
    def status(self):
        n=len(list(self.path.glob('u-*.json')))
        last=self.path/'heartbeat.json'
        age=round(time.time()-last.stat().st_mtime) if last.exists() else None
        with (self.path/'lock').open('a') as f:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: active=True
            else: active=False
        last_commit=self.path/f'u-{n-1:08d}.json'
        idle=round(time.time()-(last_commit if n else self.path/'spec.json').stat().st_mtime)
        state='complete' if (self.path/'complete.json').exists() else 'resumable'
        if active:
            state='inspect' if (age or 0)>90 or idle>self.cfg.get('stall_seconds',1800) else 'running'
        return dict(id=self.path.name,job=self.cfg['job'],state=state,units=n,heartbeat_age=age,unit_age=idle)

def launch(cfg):
    spec=snapshot(cfg)
    root=BASE/ident(spec)
    root.mkdir(exist_ok=True,parents=True)
    path=root/'spec.json'
    if not path.exists(): atomic(path,spec)
    if read(path)!=spec: raise ValueError('unexpected spec')
    return Run(root)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['launch','resume','verify','status'])
    parser.add_argument('target',nargs='?')
    a=parser.parse_args()
    if a.command=='launch':
        r=launch(read(Path(a.target)))
        print(r.path.name,flush=True)
        return r.execute()
    jobs=[p for p in sorted(BASE.glob('*')) if (p/'spec.json').exists() and p.name.startswith(a.target or '')]
    if a.command=='resume' and (not a.target or len(jobs)!=1): parser.error('specify unique run ID')
    if a.target and not jobs: parser.error('unknown run')
    for p in jobs:
        r=Run(p)
        if a.command=='resume': r.execute()
        if a.command=='verify': r.verify(require_done=True)
        print(json.dumps(r.status()))

if __name__=='__main__': main()
