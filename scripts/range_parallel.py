"""Use a spare card for the tail of the Instruct scale panel. The main worker verifies every result."""
import fcntl,sys,os
from pathlib import Path
from scripts.follow import wait_for,stop,BIG,SMALL,run

KEY=BIG[1]
def tail(fits,complete,reserve=3):
    left=[(i,r) for i,r in enumerate(fits) if i not in complete]
    # The serial queue is processing the leading unfinished treatment.
    if len(left)<=reserve:return None
    return left[-1]

def main():
    from scripts.candidates import gather,counterpart
    from scripts import range_scale,replicate
    from walshlm.queue import ident,read
    import torch
    if torch.cuda.device_count()!=1:raise ValueError('one spare card')
    plan=read(Path('results')/('range-plan-'+KEY+'.json'))
    if plan!=range_scale.plan(KEY,gather(KEY)):raise ValueError('changed development panel')
    fits=[]
    for arm in plan['treatments']:
        for t in (counterpart(arm),arm):
            if t not in fits:fits.append(t)
    def remaining():
        entries=gather(KEY)
        done={i for i,t in enumerate(fits) if 1729 in entries.get(ident(t),{}).get('runs',{})}
        return tail(fits,done)
    with Path('.local/scale-spare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            stop()
            if Path('configs/locked.json').exists():raise ValueError('selection complete')
            choice=remaining()
            if choice is None:break
            i,sig=choice
            if sig['mode']=='nv':
                # Leave shared controls to the serial worker.
                break
            wait_for('memory for spare fit',lambda:torch.cuda.mem_get_info()[0]>=12*2**30 and
                int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=10*1024**2)
            if sig['A']==4:
                p=range_scale.probe(KEY,sig)
                if p['peak']*1.5>12*2**30:raise ValueError('headroom')
            if remaining()!=choice:break
            print('tail',i,sig['mode'],sig['A'],sig['weighting'],sig['prose'],flush=True)
            rid=replicate.ensure(KEY,sig,1729,'range-scale')
            print('tail scored',i,rid,flush=True)
    print('complete spare fit queue',flush=True)

def after_small():
    if os.environ.get('ROCR_VISIBLE_DEVICES')!='0':raise ValueError('designated spare card')
    wait_for('completed small Base draws',lambda:Path('.local/panels',SMALL[0]+'-verified.json').is_file())
    if not Path('results','range-followup-'+KEY+'.json').exists():
        run('card1',15,'range_parallel','execute')
if __name__=='__main__':
    if sys.argv[1:] == ['execute']:main()
    elif sys.argv[1:] == ['after-small']:after_small()
    else:raise ValueError('action')
