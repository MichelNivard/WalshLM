"""Interrupt after two layers beyond the activation snapshot and compare to an independent control."""
import os,subprocess,sys
from pathlib import Path
from scripts.adaptive import configure
from walshlm.queue import launch,atomic,read

KEY='SmolLM2-135M'
def make(tag):
    return launch(dict(configure(KEY,mode='w2',keep=32,mix=1.,depth=9),recovery_test=tag))

def main():
    if 'crash' in sys.argv:
        r=make('interrupted')
        commit=r.commit
        def crash(*args,**kw):
            commit(*args,**kw)
            if len(r.done)==8:os._exit(86)
        r.commit=crash
        r.execute()
        return
    r=make('interrupted')
    r.verify()
    if not r.done:
        p=subprocess.run([sys.executable,'-u','-m','scripts.test_adaptive','crash'])
        assert p.returncode==86
        assert r.verify()==8 and read(r.path/'latest.json')['layers']==6
    r.execute()
    r.verify(True)
    ctrl=make('uninterrupted')
    ctrl.execute()
    ctrl.verify(True)
    def digests(worker):
        return [dict(teacher=v['metrics']['teacher_sha'],student=v['metrics']['student_sha'],packed=v['sha256']) for v in worker.done]
    assert digests(r)==digests(ctrl)
    atomic(Path('results/activation-replay.json'),dict(interrupted=r.path.name,uninterrupted=ctrl.path.name,
            forced_exit=86,recovered_from=6,interrupted_after=8,identical=digests(r)))
    print('MATCH',r.path.name,ctrl.path.name,flush=True)
    records=[]
    for opts in [dict(mode='pair',radial=True,mix=1.),dict(mode='w4',nonlinear=True,mix=0.),
                 dict(mode='nv',nonlinear=True,mix=1.),dict(mode='d4x',keep=32,mix=1.),
                 dict(mode='w2',direction='repair',mix=1.),dict(mode='w2',weight='attention',mix=1.)]:
        key=KEY+('-Instruct' if 'weight' in opts else '')
        worker=launch(configure(key,depth=1,**opts))
        worker.execute()
        worker.verify(True)
        records.append(dict(id=worker.path.name,opts=opts,metrics=worker.done[0]['metrics']))
        print('checked',opts,flush=True)
    atomic(Path('results/adaptive-probes.json'),records)
if __name__=='__main__':main()
