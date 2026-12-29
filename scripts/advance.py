"""Resume dependent development stages. Exits before timing, committing a selection, or reading final scores."""
from pathlib import Path
import sys,os,fcntl,subprocess,time,json
from scripts.follow import wait_for,finished,run,BIG,SMALL,stop

PANELS=Path('.local/panels')

def ready(key):
    if key in SMALL:
        return (finished(key,'r3',12) and finished(key,'objective-extra',20)
            and finished(SMALL[0],'drawcheck',24)
            and (key==SMALL[0] or finished(key,'chat',16)))
    return (finished(key,'wide',3) and finished(key,'page',3) and finished(key,'short',3)
        and finished(key,'pilot',6 if key==BIG[0] else 9))

def host_ok():
    val={r.split(':')[0]:int(r.split()[1]) for r in Path('/proc/meminfo').read_text().splitlines()}
    return val['MemAvailable']>=8500*1024

def command(module,*args):
    stop()
    print('checking',module,*args,flush=True)
    subprocess.run([sys.executable,'-u','-m',module,*args],check=True)
    stop()

def verified(key):
    from walshlm.queue import read,ident,atomic
    from scripts.candidates import gather,counterpart
    panel=read(PANELS/(key+'.json'))
    data=gather(key)
    refs={}
    for sig in panel['treatments']:
        sid=ident(sig)
        for tag in (sid,ident(counterpart(sig))):
            methods=data[tag]
            if not methods['eligible'] or not all(i in methods['runs'] for i in panel['seeds']):
                raise ValueError('incomplete development method '+tag)
            if methods['runs'][1729]!=panel['release_runs'][tag]:raise ValueError('changed release draw')
            refs[tag]={str(i):methods['runs'][i] for i in panel['seeds']}
    atomic(PANELS/(key+'-verified.json'),dict(panel=ident(panel),runs=refs))
    print(key,'validated',len(refs),'treatments',panel['seeds'],flush=True)

def advance(key):
    if key not in [*SMALL,*BIG] or Path('configs/locked.json').exists():raise ValueError('scope')
    gpu=os.environ.get('ROCR_VISIBLE_DEVICES')
    if gpu not in ('0','1'):raise ValueError('choose one GPU')
    card='card'+str(int(gpu)+1)
    bigger=key in BIG
    cap=15 if bigger else 12
    PANELS.mkdir(parents=True,exist_ok=True)
    with (PANELS/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_for('completed '+key+' experimental grid',lambda:ready(key))
        wait_for('shortlist comparison',lambda:all(finished(other,'short',3) for other in BIG))
        if key.endswith('Instruct'):
            base=key.removesuffix('-Instruct')
            wait_for('completed Base draw checks',lambda:(PANELS/(base+'-verified.json')).is_file())
        if bigger:
            command('scripts.range_scale','plan',key)
            wait_for('host memory for larger draws',host_ok)
            run(card,cap,'range_scale','fit',key)
            command('scripts.range_scale','verify',key)
        if key.endswith('Instruct'):
            base=key.removesuffix('-Instruct')
            wait_for('Base selection for transfer',lambda:Path('results/choices/'+base+'.json').is_file())
            command('scripts.stability','transfer',base)
            run(card,cap,'replicate','panel',str(PANELS/(key+'-transfer.json')))
        command('scripts.stability','plan',key)
        wait_for('host memory before the independent draws',host_ok)
        run(card,cap,'replicate','panel',str(PANELS/(key+'.json')))
        verified(key)
if __name__=='__main__':advance(*sys.argv[1:])
