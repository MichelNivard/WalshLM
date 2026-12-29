"""Run the final 2.5-bit page job separately on a spare device. The ordinary driver verifies it on reuse."""
import sys
from pathlib import Path
from scripts.follow import BIG,wait_for
from scripts import wide_fit

def main(key):
    if key not in BIG or Path('configs/locked.json').exists():raise ValueError('scope')
    wide_fit.validate(key,'page')
    wide_fit.anchor(key,1.)
    wait_for('12 GiB free host RAM',lambda:int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=12*1024**2)
    wide_fit.process(key,'page',2,dict(mode='w2-page',a=1,b=1,mix=1.))
    print('complete range tail',key)

if __name__=='__main__':main(*sys.argv[1:])
