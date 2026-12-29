"""Descriptive rank correlation of screen error with downstream development quality."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from walshlm.queue import atomic,read,sha

def ranks(v):
    x=np.array(v)
    return 1+(x[:,None]>x).sum(1)+.5*((x[:,None]==x).sum(1)-1)

def rho(rows,field,target):
    if len(rows)<3:return None
    x,y=[ranks([r[t] for r in rows]) for t in (field,target)]
    if not (x.std() and y.std()):return None
    return float(np.corrcoef(x,y)[0,1])

def scores(key):
    skip=read(Path('results/superseded.json'))
    by={}
    for f in (Path('.local/grid')/key).glob('*/*.json'):
        if f.parent.name not in ('cross','r1','r2','chat','pilot','anchor','short'):continue
        row=read(f)
        if row['id'] in skip:continue
        t=row['recipe']
        if t.get('a',1)!=1 or t.get('b',1)!=1 or t.get('prose') or t.get('emphasis'):continue
        if t['mode']=='nv':k=126
        else:k=t.get('keep',128)
        grouping=(t['mode'],t.get('mix',0.),k,t.get('direction','nearest'),t.get('weight','uniform'),
                  t.get('nonlinear',False),t.get('radial',False))
        p=Path('results/dev/fitted')/key/(row['id']+'.json')
        if row['result_sha']!=sha(p):raise ValueError('stale record')
        if grouping in by:raise ValueError('duplicate treatment')
        by[grouping]=read(p)
    return by

def report(key):
    small='135M' in key
    chat=key.endswith('Instruct')
    methods=scores(key)
    start=Path('results/dev/initial')/key
    initial={p.stem:read(p) for p in start.glob('*.json')}
    summary={k:{f:v[f] for f in ('total','primary','generated_scores')} for k,v in initial.items() if k in ('bf16','nv')}
    screens={}
    for stage in (['round1','horizon'] if small else ['transfer']):
        doc=read(Path('results')/(stage+'-'+key+'.json'))
        table=defaultdict(list)
        for r in doc.get('rows',doc.get('records')):
            table[r['mode'],r['method'],r.get('choices')].append(r)
        panel=[]
        for (mode,label,keep),cells in sorted(table.items()):
            if mode not in ('nv','w2','w4','pair','d4x'):continue
            teacher=label=='initial'
            qualifier='nearest'
            mix=float(mode!='w4' and mode!='nv')
            attention='uniform'
            if stage=='horizon':
                keep=126 if mode=='nv' else 128
                mix=float(label in ('post','radial','gradient'))
                if label in ('hybrid','attention','shuffled'):attention=label
                def local(side):return [r['results'][side][-1]['post_relative'] for r in cells]
            else:
                if label=='reverse-feedback':qualifier='repair'
                elif label not in ('nearest','initial','full'):continue
                def local(side):return [r[side] for r in cells]
            if teacher:
                item=initial.get(mode)
            else:
                item=methods.get((mode,mix,keep,qualifier,attention,label=='gradient',label=='radial'))
            if not item:continue
            if len(cells)!=(3 if stage=='horizon' else 6):raise ValueError('screen count')
            def geo(side):return float(np.exp(np.log(local(side)).mean()))
            panel.append(dict(mode=mode,method=label,keep=keep,run=item['method'],
                cal=geo('cal'),dev=geo('dev'),nll=item['total']['nll'],primary_loss=-item['primary'] if chat else item['primary'],
                total=item['total'],generated_scores=item['generated_scores']))
        groups={}
        for g in ['all','fits','w4','pair','w2','nv']:
            rows=[r for r in panel if g=='all' or (r['method']!='initial' and g in ('fits',r['mode']))]
            groups[g]={'n':len(rows),**{f+'_'+t:rho(rows,f,t) for f in ('cal','dev') for t in ('nll','primary_loss')}}
        screens[stage]=dict(rows=panel,spearman=groups)
        print(key,stage,len(panel),'fits',groups['fits'],flush=True)
    atomic(Path('results')/('screen-link-'+key+'.json'),dict(key=key,references=summary,screens=screens,
        statistic='Spearman midranks. Positive means lower reconstruction error ranks with lower development loss. Null for fewer than three or constant ranks.'))
if __name__=='__main__':
    for k in sys.argv[1:]:report(k)
