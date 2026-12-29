"""Choose kernels on randomized synthetic workloads only, before any held-out scoring."""
from pathlib import Path
from statistics import median
import math,sys,hashlib,json

PROFILES={'hip':'hip-tile-profile','triton':'triton-tiles-profile'}
MODES=('nv','w4','w4-wide','w4-page','pair','pair-wide','pair-page','w2','w2-wide','w2-page')
DIMS=((576,576),(1536,576),(576,1536),(2048,2048),(8192,2048),(2048,8192))
DEFAULT={'hip':'0','triton':'v2'}

def candidate(variants,runtime):
    pilot=DEFAULT[runtime]
    times={}
    for key,v in variants.items():
        if not (0<=v['error']<=.01):raise ValueError('numerical gate')
        raw=v['event_ms']
        if (len(raw)!=11 or not raw[0] or len({len(r) for r in raw})!=1 or
            any(not math.isfinite(t) or t<0 for r in raw for t in r)):raise ValueError('round coverage')
        series=list(map(median,raw))
        if min(series)<=0 or not math.isclose(median(series),v['round_medians_ms']['median'],rel_tol=1.e-10):
            raise ValueError('timer consistency')
        times[key]=series
    reference=median(times[pilot])
    results={}
    for k,t in times.items():
        wins=sum(a<b for a,b in zip(t,times[pilot],strict=True))
        faster=median(t)<=.95*reference and wins>=8
        results[k]=dict(wins=wins,pass_gate=faster,median_ms=median(t),speed_ratio=reference/median(t))
    qualified=[k for k,e in results.items() if e['pass_gate'] or k==pilot]
    selected=min(qualified,key=lambda k:(results[k]['median_ms'],k))
    return dict(pilot=pilot,selected=selected,stats=results,shape=variants[selected].get('shape'))

def analyze(runtime,path):
    source=path.read_bytes()
    results={}
    for panel in json.loads(source)['profiles']:
        for row in panel['rows']:
            key=(row['mode'],row['output'],row['input'],row['batch'])
            if key in results:raise ValueError('duplicate profile')
            results[key]=candidate(row['variants'],runtime)
    dims=DIMS+(((192,576),) if runtime=='triton' else ())
    expected={(mode,m,n,b) for mode in MODES for m,n in dims for b in (1,4,128)}
    if set(results)!=expected:raise ValueError('profile coverage')
    rows=[dict(mode=mode,output=m,input=n,batch=b,**r) for (mode,m,n,b),r in sorted(results.items())]
    return dict(runtime=runtime,sha256=hashlib.sha256(source).hexdigest(),rows=rows)

def emit(data):
    hip=['// Generated from measured HIP events by runtime/tuning.py.',
         'static inline int wl_pick(int mode,int m,int n,int batch) {',
         '    int b=batch>=128 ? 128 : batch;',
         '    if (b!=1 && b!=4 && b!=128) return 0;',
         '    switch (mode) {']
    for mode in MODES:
        active=[r for r in data['hip']['rows'] if r['mode']==mode and r['selected']!='0']
        if not active:continue
        hip.append('    case GGML_TYPE_WALSH_'+mode.upper().replace('-','_')+':')
        for r in active:
            hip.append('        if (m=={output} && n=={input} && b=={batch}) return {selected};'.format(**r))
        hip.append('        break;')
    hip.extend(['    default: break;','    }','    return 0;','}'])
    py=['"""Generated from measured Triton events by runtime/tuning.py."""','TILES={']
    for r in data['triton']['rows']:
        if r['selected']==r['pilot']:continue
        shape=tuple(r['shape'])
        if len(shape)!=4 or not all(isinstance(n,int) and n>0 for n in shape):raise ValueError('tile fields')
        key=tuple(r[k] for k in ('mode','output','input','batch'))
        py.append(f'    {key!r}:{shape!r},')
    py.append('}')
    return {'runtime/choices.h':'\n'.join(hip)+'\n','walshlm/tiles.py':'\n'.join(py)+'\n'}

def main(verify):
    report={k:analyze(k,Path('results')/(name+'.json')) for k,name in PROFILES.items()}
    files=emit(report)
    for k,d in report.items():
        print(k,sum(x['selected']!=x['pilot'] for x in d['rows']),'changed of',len(d['rows']))
    files['results/kernel-choices.json']=json.dumps(report,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n'
    for name,data in files.items():
        path=Path(name)
        if path.exists() or verify:
            if path.read_text()!=data:raise ValueError('changed dispatch '+name)
        else:
            tmp=path.with_suffix('.partial')
            tmp.write_text(data)
            tmp.replace(path)
if __name__=='__main__':main('--verify' in sys.argv)
