"""Queue dependent studies behind completed experiments and enforce per-card memory headroom."""
from pathlib import Path
import sys,time,os,subprocess,fcntl,json
ROOT=Path('.local/grid')
SMALL=['SmolLM2-135M','SmolLM2-135M-Instruct']
BIG=['SmolLM2-1.7B','SmolLM2-1.7B-Instruct']

def finished(key,stage,count):
    return len(list((ROOT/key/stage).glob('*.json')))==count

def stop():
    if Path('.local/STOP').exists():raise SystemExit('stop requested')

def wait_for(label,check):
    start=time.monotonic()
    last=-1000
    while not check():
        stop()
        dt=time.monotonic()-start
        if dt-last>120:
            print('waiting for',label,int(dt),flush=True)
            last=dt
        time.sleep(10)
    stop()

def run(card,capacity,module,*args):
    path=Path('/sys/class/drm')/card/'device'
    def space():
        free=int((path/'mem_info_vram_total').read_text())-int((path/'mem_info_vram_used').read_text())
        return free>=capacity*2**30
    wait_for(str(capacity)+' GiB available on '+card,space)
    cmd=['-u','-m','scripts.temperatures',card,'scripts.'+module,*args]
    print('launch',cmd,flush=True)
    subprocess.run([sys.executable,*cmd],check=True)
    stop()

def main(stage):
    gpu=int(os.environ['ROCR_VISIBLE_DEVICES'])
    card='card'+str(gpu+1)
    with Path('.local/follow-'+stage+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='ranges':
            wait_for('GPU scoring fixture',lambda:Path('results/offload-fixture-cuda.json').exists())
            wait_for('packed range kernels',lambda:Path('results/range-runtime-cuda.json').exists())
            wait_for('both large local controls',lambda:all(finished(k,'anchor',3+int(k.endswith('Instruct'))) or
                (ROOT/k/'anchor'/'anchor-002.json').exists() for k in BIG))
            run(card,7,'wide_fit','wide',*SMALL)
            wait_for('final prose anchor',lambda:finished(BIG[1],'anchor',4))
            run(card,11,'wide_fit','wide',*BIG)
            run(card,7,'wide_fit','page',*SMALL)
            run(card,11,'wide_fit','page',*BIG)
        elif stage=='second':
            wait_for('corrected Instruct runs',lambda:finished(SMALL[1],'recheck',24))
            run(card,7,'research',*reversed(SMALL))
        elif stage=='third':
            wait_for('completed calibration curves',lambda:all(Path('results/trajectory-'+k+'.json').exists() and json.loads(Path('results/trajectory-'+k+'.json').read_text()).get('cross_complete') and not json.loads(Path('results/trajectory-'+k+'.json').read_text())['pending'] for k in SMALL))
            wait_for('both second rounds',lambda:all(finished(k,'r2',n) for k,n in zip(SMALL,[8,16])))
            run(card,8,'multilayer','fit',*SMALL)
        elif stage=='curves':
            wait_for('first small objective panel',lambda:finished(SMALL[0],'objective',16))
            wait_for('both allocations',lambda:all(Path('results/allocation-'+k+'.json').exists() for k in SMALL))
            wait_for('large matched anchors',lambda:finished(BIG[1],'anchor',4))
            run(card,12,'trajectory',SMALL[0],'--execute')
            wait_for('corrected Instruct grid',lambda:finished(SMALL[1],'recheck',24) and finished(SMALL[1],'cross',64))
            run(card,12,'trajectory',SMALL[1],'--execute')
        else:raise ValueError(stage)
        print('complete',stage,flush=True)

if __name__=='__main__':main(*sys.argv[1:])
