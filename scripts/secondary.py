"""Schedule the second large shortlist length and the prespecified draw interaction check."""
from pathlib import Path
import os,sys,fcntl
from scripts.follow import finished,run,wait_for,SMALL,BIG
from walshlm.queue import read,sha

def verified(key,stage,count):
    if not finished(key,stage,count):return False
    for p in (Path('.local/grid')/key/stage).glob('*.json'):
        m=read(p)
        dest=Path('results/dev/fitted')/key/(m['id']+'.json')
        if m['result_sha']!=sha(dest):raise ValueError('incompatible panel')
    return True

def start(which):
    i=os.environ['ROCR_VISIBLE_DEVICES']
    if i not in ('0','1'):raise ValueError('expected one GPU')
    card='card'+str(int(i)+1)
    with Path('.local/secondary-'+which+'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if which=='short':
            wait_for('completed large pilot controls',lambda:verified(BIG[0],'pilot',6) and verified(BIG[1],'pilot',9))
            run(card,12,'replicate','short',*BIG)
            if not all(verified(k,'short',3) for k in BIG):raise ValueError('large transfer')
        elif which=='range-chat':
            wait_for('reciprocal Base swaps',lambda:all(Path('results/intervention-'+BIG[0]+'-'+label+'.json').exists()
                for label in ('inject','restore')))
            wait_for('wide Instruct census',lambda:Path('results/range-quality-'+BIG[1]+'.json').exists())
            run(card,10,'intervention','measure',BIG[1])
        elif which=='draws':
            wait_for('finished small Instruct calibration arms',lambda:verified(SMALL[1],'chat',16))
            wait_for('lower-memory large scoring',lambda:verified(BIG[1],'pilot',9))
            run(card,8,'draw_check')
            if not verified(SMALL[0],'drawcheck',24):raise ValueError('missing interaction')
        else:raise ValueError(which)
        print('complete',which,flush=True)

if __name__=='__main__':start(*sys.argv[1:])
