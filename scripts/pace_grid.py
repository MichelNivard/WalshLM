"""Thermal pacing for already running study grid children. No driver or power changes."""
from pathlib import Path
import os,sys,signal,time,fcntl
from scripts.temperatures import readings
from scripts.supervise import workers

def target(key):
    for stage in ('cross','objective','chat'):
        for pid in workers(key,stage):
            try:
                fd=os.pidfd_open(pid)
                args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                if (Path(f'/proc/{pid}/cwd').resolve()==Path.cwd() and
                    args[-5:]==[b'-m',b'scripts.grid',key.encode(),stage.encode(),b'']):
                    return fd,pid
                os.close(fd)
            except (FileNotFoundError,ProcessLookupError):continue
    return None,None

def pace(device):
    key={'card1':'SmolLM2-135M','card2':'SmolLM2-135M-Instruct'}[device]
    with Path('.local/pace-'+device+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=time.time()
        while not Path('.local/STOP').exists():
            fd,pid=target(key)
            if fd is None:
                if time.time()-last>300:break
                time.sleep(3)
                continue
            print('monitor',pid,key,flush=True)
            paused=False
            try:
                while not Path('.local/STOP').exists() and Path(f'/proc/{pid}').exists():
                    last=time.time()
                    vals=readings(device)
                    gap=min(limit-value for value,limit in vals.values())
                    if not paused and gap<=11:
                        signal.pidfd_send_signal(fd,signal.SIGSTOP)
                        paused=True
                        print('cooling',int(last),pid,vals,flush=True)
                    elif paused and gap>=15:
                        signal.pidfd_send_signal(fd,signal.SIGCONT)
                        paused=False
                        print('continuing',int(last),pid,vals,flush=True)
                    time.sleep(.5)
            except ProcessLookupError:pass
            finally:
                if paused:
                    try:signal.pidfd_send_signal(fd,signal.SIGCONT)
                    except ProcessLookupError:pass
                os.close(fd)

def terminate(*args):raise SystemExit(0)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,terminate)
    pace(sys.argv[1])
