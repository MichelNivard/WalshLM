"""Read-only local progress. Does not open any locked answers or test scores."""
from pathlib import Path
import time,os,json,statistics,re,sys

LOG=Path('.local/logs')
GRID=Path('.local/grid')
RUN=Path('.local/runs')
CHECKPOINTS=tuple('SmolLM2-'+i+j for i in ('135M','1.7B') for j in ('','-Instruct'))

def load(f):return json.loads(f.read_bytes())

def summaries():
    for key in CHECKPOINTS:
        stages={}
        for folder in sorted((GRID/key).glob('*')):
            records=[]
            for path in folder.glob('*.json'):
                row=load(path)
                if 'start' in row and 'finish' in row:records.append((row['finish'],row['finish']-row['start']))
                else:records.append((path.stat().st_mtime,None))
            if not records:continue
            recent=[duration for _,duration in sorted(records)[-5:] if duration is not None]
            typical=round(statistics.median(recent)) if recent else None
            stages[folder.name]=dict(complete=len(records),last5_median_s=typical)
        yield key,stages

def active(now):
    current=[]
    for f in RUN.glob('*/heartbeat.json'):
        if now-f.stat().st_mtime>900 or (f.parent/'complete.json').exists():continue
        d=load(f)
        config=load(f.parent/'spec.json')['config']
        current.append(dict(id=f.parent.name,age_s=round(now-d['time']),job=config.get('job'),unit=d['unit'],
            complete=d['completed'],key=config.get('key',config.get('checkpoint')),mode=config.get('mode'),
            A=config.get('A'),B=config.get('B'),pid=d['pid']))
    return sorted(current,key=lambda x:x['age_s'])

def workers(now):
    names=['curves','ranges','second','third','short','draws','short-draws','promote','advance-small','advance-large',
        'advance-small-chat','advance-large-chat','gradient','low-base','chat-range','range-spare','judge-ranges',
        'chat-report','idle-profile','probe-profile','triton_profile-profile','base-timing','dispatch-hip','dispatch-triton',
        'instruct-timing','draw-spare','last-control','development-check','attention-check']
    for name in names:
        path=LOG/(name+'.log')
        if not path.exists():continue
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-32768))
            lines=f.read().decode('utf8','replace').splitlines()
        last=next((x for x in reversed(lines) if x.strip() and not x.startswith(('cooling','sensors','continuing'))),'')
        elapsed=round(now-path.stat().st_mtime)
        # Keep the terminal entry local. Public logs use structured manifests instead of arbitrary stdout.
        status='failed' if re.search(r'(Error|Exception):',last) else 'complete' if last.startswith(('complete ','large pilot controls complete')) else \
            'inspect' if elapsed>=600 else 'waiting' if last.startswith('waiting') else 'recent'
        if name.startswith('advance-') and re.fullmatch(r'SmolLM2-\S+ validated \d+ treatments \[.*\]',last):
            status='complete'
        if name in ('chat-report','idle-profile','base-timing','instruct-timing','development-check','attention-check'):
            if any(row.startswith(('done profiles','done contrasts','Base timing and selections verified',
                                   'Instruct timing and selections verified','Complete development checks','attention checks finished')) for row in lines[-2:]):status='complete'
            elif last.startswith('Waiting for'):status='waiting'
        yield name,dict(age_s=elapsed,status=status,message=last[:120])

def observe():
    now=time.time()
    report=dict(time=int(now),stop=Path('.local/STOP').exists(),fits=dict(summaries()),units=active(now),
        workers=dict(workers(now)),devices={})
    for card in ('card1','card2'):
        dev=Path('/sys/class/drm')/card/'device'
        if not (dev/'mem_info_vram_used').exists():continue
        state=dev/'power/runtime_status'
        if state.exists() and state.read_text().strip()=='suspended':
            report['devices'][card]=dict(runtime_status='suspended')
            continue
        report['devices'][card]=dict(vram_bytes=int((dev/'mem_info_vram_used').read_text()),
             busy=int((dev/'gpu_busy_percent').read_text()),temperatures_C={t.stem:int(t.read_text())/1000
                for t in (dev/'hwmon').glob('*/temp*_input')})
    return report

if __name__=='__main__':
    d=observe()
    if '--json' in sys.argv:print(json.dumps(d,sort_keys=True,indent=2))
    else:
        print('STOP' if d['stop'] else 'RUN',time.asctime(time.gmtime(d['time'])),'UTC')
        for k,r in d['devices'].items():
            if r.get('runtime_status')=='suspended':
                print(k,'suspended')
                continue
            print(k,round(r['vram_bytes']/2**30,2),'GiB',r['busy'],'%',r['temperatures_C'])
        for key,z in d['fits'].items():print(key,' '.join(k+'='+str(r['complete']) for k,r in z.items()))
        for r in d['units']:
            print(r['id'][:10],r['key'],r['mode'],r['A'],r['B'],r['unit'],r['age_s'],'s since heartbeat')
        for k,r in d['workers'].items():
            if r['status'] in ('inspect','failed') or '--workers' in sys.argv:
                print(k,r['status'],r['age_s'],r['message'])
