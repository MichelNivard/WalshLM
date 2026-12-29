"""Optionally pace this process's own child at the local GPU's thermal limits. Read-only sysfs."""
from pathlib import Path
import os,subprocess,sys,signal,time

def readings(device):
    path=Path('/sys/class/drm')/device/'device'/'hwmon'
    root,=path.glob('hwmon*')
    return {p.name.split('_')[0]:(int(p.read_text())/1000,int(p.with_name(p.name.replace('_input','_crit')).read_text())/1000)
            for p in root.glob('temp*_input') if p.with_name(p.name.replace('_input','_crit')).exists()}

def main(device,module,*args):
    if module not in ('scripts.draw_parallel','scripts.range_parallel','scripts.controls','scripts.range_tail','scripts.gradient_screen','scripts.anchors','scripts.recheck','scripts.research','scripts.trajectory','scripts.promote','scripts.allocate','scripts.multilayer','scripts.wide_gpu','scripts.page_gpu','scripts.replicate','runtime.importance','scripts.draw_check','scripts.intervention','scripts.test_ranges','scripts.offload_score','scripts.wide_fit','scripts.range_scale','release.verify','evaluation.deployed','evaluation.tokens','evaluation.chat_run','evaluation.core_run','evaluation.judge','evaluation.rewrite_review'):
        raise ValueError('unknown study worker')
    if not readings(device):raise ValueError('no sensors')
    p=subprocess.Popen([sys.executable,'-u','-m',module,*args])
    paused=False
    last=0
    try:
        while p.poll() is None:
            vals=readings(device)
            gap=min(limit-value for value,limit in vals.values())
            if not paused and gap<=10:
                p.send_signal(signal.SIGSTOP)
                paused=True
                print('cooling',int(time.time()),vals,flush=True)
            elif paused and (gap>=16 or Path('.local/STOP').exists()):
                p.send_signal(signal.SIGCONT)
                paused=False
                print('continuing',int(time.time()),vals,flush=True)
            if time.monotonic()-last>45:
                print('sensors',int(time.time()),vals,'paused',paused,flush=True)
                last=time.monotonic()
            time.sleep(2)
        return p.returncode
    finally:
        if p.poll() is None and paused:p.send_signal(signal.SIGCONT)

if __name__=='__main__':sys.exit(main(*sys.argv[1:]))

