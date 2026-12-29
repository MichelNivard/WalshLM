"""Control the primary cross. Positive effects improve development selection score."""
import sys
from pathlib import Path
from itertools import product
from walshlm.queue import atomic,read,sha
from walshlm.ranking import effect

MODES=('nv','w2','pair','w4')

def panel(key):
    root=Path('.local/grid')/key
    result={}
    excluded=read(Path('results/superseded.json'))
    for phase in ('cross','recheck','extend'):
        for f in (root/phase).glob('*.json'):
            x=read(f)
            if x['id'] in excluded:continue
            p=Path('results/dev/fitted')/key/(x['id']+'.json')
            if x['result_sha']!=sha(p):raise ValueError(x['id'])
            r=x['recipe']
            cell=r['mode'],r['mix'],r['a'],r['b']
            if cell in result:raise ValueError(cell)
            result[cell]=read(p)
    return result

def analyze(key):
    scores=panel(key)
    out=[]
    waiting=[]
    for mode,mix in product(MODES,(0.,1.)):
        def cell(a,b):return scores.get((mode,mix,a,b))
        if not all(cell(i,j) for i in (1,16) for j in (1,16)):continue
        row=dict(mode=mode,mix=mix,corners={})
        for i,j in product((1,16),repeat=2):
            r=cell(i,j)
            row['corners'][f'{i}-{j}']=dict(id=r['method'],quality=r['total'],primary=r['primary'])
        row['joint_gain']=effect([(1,cell(16,16)),(-1,cell(1,1))])
        row['interaction']=effect([(1,cell(16,16)),(-1,cell(16,1)),(-1,cell(1,16)),(1,cell(1,1))])
        for axis in ('A','B'):
            def point(n):return cell(n,1) if axis=='A' else cell(1,n)
            curve={}
            for low,high in [(1,2),(2,4),(1,16),(4,16),(16,32),(32,64)]:
                if point(low) and point(high):
                    curve[f'{low}-{high}']=effect([(1,point(high)),(-1,point(low))])
            curve['1-16_at_16']=effect([(1,cell(16,16)),(-1,cell(1,16) if axis=='A' else cell(16,1))])
            for compare,n in [('4-16',32),('16-32',64)]:
                if compare not in curve:break
                e=curve[compare]
                if e['gain']<=e['se']+1.e-14:break
                if not point(n):
                    waiting.append((axis,mix,mode,n))
                    break
            row[axis]=curve
        out.append(row)
    for axis,mix,mode,n in waiting.copy():
        ctrl=('nv',mix,n,1) if axis=='A' else ('nv',mix,1,n)
        if ctrl not in scores:waiting.append((axis,mix,'nv',n))
    jobs=[]
    for axis,mix,mode,n in sorted(set(waiting)):
        j=MODES.index(mode)+4*int(mix)+8*int(axis=='B')+16*int(n==64)
        jobs.append((j,dict(mode=mode,mix=mix,a=n if axis=='A' else 1,b=n if axis=='B' else 1)))
    base=Path('results/dev/initial')/key
    reference={name:read(base/(name+'.json'))['total'] for name in ('bf16','nv')}
    full=sum(max(k[2:])<=16 for k in scores)==64
    report=dict(checkpoint=key,split='development',cross_complete=full,reference=reference,
        orientation='positive means lower mean domain NLL or higher generated macro-average',
        selection='extend when paired improvement exceeds one paired bootstrap SE',groups=out,pending=jobs)
    atomic(Path('results')/('trajectory-'+key+'.json'),report)
    return report

def capacity(n):
    import os,time
    gpu=os.environ.get('ROCR_VISIBLE_DEVICES','')
    if gpu not in ('0','1'):raise ValueError('select a single study GPU')
    root=Path('/sys/class/drm')/('card'+str(int(gpu)+1))/'device'
    needed=(13 if n==64 else 8)*2**30
    while int((root/'mem_info_vram_total').read_text())-int((root/'mem_info_vram_used').read_text())<needed:
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        print('waiting for free memory',n,flush=True)
        time.sleep(20)

def execute(key):
    from scripts.recheck import process
    while True:
        r=analyze(key)
        if not r['cross_complete']:raise ValueError('finish the 64 cells first')
        if not r['pending']:break
        for j,c in r['pending']:
            n=max(c['a'],c['b'])
            capacity(n)
            if n==64:
                rid=process(key,'extension-probe',j,dict(c,depth=1))
                state=read(Path('.local/runs')/rid/'u-00000000.json')['metrics']
                if state['input_tokens']!=524288:raise ValueError('extension coverage')
                print('64x peak bytes',state['peak'],rid,flush=True)
                capacity(n)
            process(key,'extend',j,c)

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='--execute':continue
        if '--execute' in sys.argv:execute(key)
        r=analyze(key)
        for group in r['groups']:
            print(key,group['mode'],group['mix'],*(round(group[j]['gain'],6) for j in ('joint_gain','interaction')))
        print('planned',r['pending'])

