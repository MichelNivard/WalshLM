"""Sample the study's own RSS and per-device clocks, temperature and memory using read-only Linux counters."""
import threading,time
from pathlib import Path
import numpy as np

def memory(pid):
    try:
        proc=Path('/proc')/str(pid)/'status'
        return {r[0][:-1]:1024*int(r[1]) for r in map(str.split,proc.read_text().splitlines()) if r and r[0] in ('VmRSS:','VmHWM:')}
    except (FileNotFoundError,ProcessLookupError):return {}

def hardware(card):
    root=Path('/sys/class/drm')/card/'device'
    if (root/'vendor').read_text().strip()!='0x1002':raise ValueError('device is not AMD')
    h,=(root/'hwmon').glob('hwmon*')
    def sensor(path):
        try:return int(path.read_text())
        except (FileNotFoundError,ValueError,PermissionError):return None
    data=dict(vram=sensor(root/'mem_info_vram_used'),busy_pct=sensor(root/'gpu_busy_percent'),
        memory_busy_pct=sensor(root/'mem_busy_percent'),
        core_hz=sensor(h/'freq1_input'),memory_hz=sensor(h/'freq2_input'),power_uw=sensor(h/'power1_average'))
    margin=[]
    for j in (1,2,3):
        value=sensor(h/f'temp{j}_input')
        threshold=sensor(h/f'temp{j}_crit')
        data['temp'+str(j)+'_mc']=value
        if None not in (value,threshold):margin.append(threshold-value)
    if not margin or data['vram'] is None:raise ValueError('sensors unavailable')
    data['margin_mc']=min(margin)
    return data

def summary(samples):
    if not samples:raise ValueError('no observations')
    out={}
    for k in samples[0]:
        x=[v[k] for v in samples if k in v and v[k] is not None]
        out[k]=dict(min=min(x),max=max(x),median=float(np.median(x))) if len(x) else None
    return out

class Monitor:
    def __init__(self,cards,pid,period=.1):
        self.cards=cards
        self.pid=pid
        self.worker=None
        self.period=period
        self.rows=[]
        self.stop=threading.Event()
        self.error=None
    def read(self):
        own=memory(self.pid)
        child=memory(self.worker) if self.worker else {}
        sample=dict(at=time.monotonic_ns(),devices=[hardware(k) for k in self.cards],
            rss=own['VmRSS']+child.get('VmRSS',0),parent_hwm=own.get('VmHWM'),child_hwm=child.get('VmHWM'))
        self.rows.append(sample)
        return sample
    def record(self):
        try:
            while not self.stop.wait(self.period):self.read()
        except BaseException as exc:self.error=exc
    def __enter__(self):
        self.before=self.read()
        self.thread=threading.Thread(target=self.record,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,kind,*args):
        self.stop.set()
        self.thread.join()
        if self.error is not None and kind is None:raise self.error
    def report(self,offset=0):
        s=self.rows[offset:]
        if not s:raise ValueError('no samples in interval')
        data={c:summary([r['devices'][i] for r in s]) for i,c in enumerate(self.cards)}
        for i,c in enumerate(self.cards):
            data[c]['incremental_peak']=data[c]['vram']['max']-self.before['devices'][i]['vram']
        return dict(samples=len(s),seconds=(s[-1]['at']-s[0]['at'])*1.e-9,devices=data,peak_rss=max(r['rss'] for r in s),
            parent_hwm=max(r['parent_hwm'] or 0 for r in s),child_hwm=max(r['child_hwm'] or 0 for r in s))

