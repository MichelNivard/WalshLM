"""Development trajectories, window composition and the reliability of screening."""
import csv,hashlib,io,math,statistics
from pathlib import Path
from .evidence import quality
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM,PINS

LABELS={'matched NVFP4':'NVFP4 fit','w4':'4.5 bits','pair':'3 bits','w2':'2.5 bits'}
def rows(key,stages):
    p=Path('results/development.csv')
    data=p.read_bytes()
    PINS[str(p)]=hashlib.sha256(data).hexdigest()
    tab=[r for r in csv.DictReader(io.StringIO(data.decode())) if r['stage'] in stages and
         r['checkpoint']==key and r['superseded']=='0']
    for r in tab:
        if r['seed']!='1729' or r['method'] not in LABELS:raise ValueError('calibration panel')
    return tab

def reference(b,size):
    baselines=[]
    for suffix in ('','-Instruct'):
        src=result('dev/initial/SmolLM2-'+size+suffix+'/nv')
        baselines.append(' / '.join(quality(src)))
    label='Original NVFP4   ·   '+size+'   ·   PPL / Agree % / Correct %'
    b.rect(LEFT,b.y,506,17,LIGHT)
    b.text(LEFT+5,b.y+11.5,label,'SansBold',8.4,BLUE,width=225)
    b.text(RIGHT-5,b.y+11.5,'Base   '+baselines[0]+'       Instruct   '+baselines[1],'Sans',8.5,INK,'right',266)
    b.y+=21

def curves(b):
    b.start('Calibration    /    Development data','What did the next doubling buy?')
    b.para('We varied one stage at a time and held the other at 8,192 tokens. The graphs show changes from the first point. Each tick doubles the input budget. The main cross skipped 8×. We extended beyond 16× when the latest improvement exceeded one paired standard error, adding the corresponding NVFP4 controls.')
    b.note('The four panels show the 3-bit paired code at 135M. Higher is better. Blue squares vary stage A and brown circles vary stage B. A missing point means the experiment stopped on that axis.')
    for chat in [False,True]:
        key='SmolLM2-135M'+('-Instruct' if chat else '')
        study=result('trajectory-'+key)
        if study['pending'] or not study['cross_complete']:raise ValueError('unfinished curve')
        data=rows(key,{'cross','extend','recheck'})
        series={(r['method'],int(float(r['norm_mix'])),int(r['A']),int(r['B'])):float(r['selection_score']) for r in data}
        if len(series)!=len(data):raise ValueError('duplicate cell')
        b.head('Instruct    /    Change in successes out of 96' if chat else 'Base    /    Reduction in NLL, nats')
        for mix in (0,1):
            x0=LEFT+42+mix*255
            y0=b.y+21
            w,h=193,93
            ticks=[-6,0,6,12] if chat else [-.012,0,.012,.024,.036,.048]
            def px(i):return x0+math.log2(i)*w/6
            def py(v):
                if not ticks[0]-.00001<=v<=ticks[-1]+.00001:raise ValueError(v)
                return y0+h*(ticks[-1]-v)/(ticks[-1]-ticks[0])
            b.text(x0+w/2,b.y+9,'Post-normalization' if mix else 'Raw residual','SansBold',9.5,BLUE,'center')
            for n in (1,2,4,8,16,32,64):
                b.text(px(n),y0+h+14,str(n)+'×','Sans',8.5,DIM,'center')
            for tick in ticks:
                b.rule(py(tick),x0,x0+w,INK if not tick else RULE,.6 if not tick else .36)
                b.text(x0-6,py(tick)+3,str(tick),'Sans',8.7,DIM,'right')
            for stage,color in [(0,BLUE),(1,WARM)]:
                prev=None
                for n in (1,2,4,16,32,64):
                    idx=('pair',mix,1 if stage else n,n if stage else 1)
                    if idx not in series:break
                    x=px(n)
                    y=py((series[idx]-series['pair',mix,1,1])*(96 if chat else -1))
                    if prev:
                        b.c.setLineWidth(1.45)
                        b.c.setStrokeColor(color)
                        b.c.line(prev[0],792-prev[1],x,792-y)
                    if stage:
                        b.c.setFillColor(color)
                        b.c.circle(x,792-y,2.4,stroke=0,fill=1)
                    else:b.rect(x-2.5,y-2.5,5,5,color)
                    prev=x,y
        b.y+=137
    b.head('A first-draw gain can disappear with more data')
    b.para('At 3 bits with post-normalization, Base benefited more from increasing stage B. The last doubling reversed some of the gain. For Instruct, increasing stage A under raw loss raised the pass count from 6 to 11 at 32×, then reduced it to 8. On the same prompts, 32× to 64× changed success by −3.13 percentage points, with a paired 95% interval from −7.29 to 0.00.')
    b.note('Across the eight objectives and methods on each checkpoint, 17 Base and nine Instruct extensions ran. The curves describe the first draw. Optional continuation and selection on these data make the intervals exploratory.')

    reference(b,'135M')
    timings=result('fit-time')['runs']
    pooled=[r for k in ('SmolLM2-135M','SmolLM2-135M-Instruct') for r in rows(k,{'cross','extend','recheck'})]
    columns=[1,2,4,16,32,64]
    by=[[timings[r['run_id']] for r in pooled if max(int(r['A']),int(r['B']))==u] for u in columns]
    b.table(['Max of A and B',*[str(v)+'×' for v in columns]],[
        ['Fits',*[len(group) for group in by]],
        ['Median elapsed, s',*[f"{statistics.median(r['elapsed_s'] for r in group):.1f}" for group in by]]],
        [146]+[60]*6,height=15.)
    b.note('Durations include packing, pauses and shared device time. The 16× bin includes all three corners using that budget. Changes in workload and concurrent jobs limit the interpretation of differences in wall time.')

def context(b):
    b.start('Calibration    /    Matched budgets','Document diversity and context length')
    b.para('A longer sequence changes both the examples seen by the model and the available attention history. We separated the effects. Each stage used 8,192 tokens, the post-normalization objective and the original spacing map. The same Instruct weights and chat teacher were used in both conversation conditions.')
    for chat in (False,True):
        key='SmolLM2-135M'+('-Instruct' if chat else '')
        tab=rows(key,{'context'})
        index={(r['method'],r['variant']):r for r in tab}
        b.head('135M Instruct    /    Rendered conversations' if chat else '135M Base    /    Equal parts Wikipedia and Python')
        desc=('We used the same long dialogues with attention reset every 1,024 tokens or with full history within each dialogue. The last dialogue could end at the budget boundary.' if chat else 'Short uses eight distinct documents. Long takes 4,096 tokens each from two other documents. Reset uses those same long tokens in eight separate 1,024-token windows.')
        b.note(desc)
        table=[]
        for method,label in LABELS.items():
            for kind in (['segmented','long'] if chat else ['short','segmented','long']):
                r=index[method,kind]
                vals=[float(r[k]) for k in ('perplexity','BF16_agreement_pct','next_token_accuracy_pct','selection_score')]
                table.append([label,{'short':'Short','long':'Long','segmented':'Reset'}[kind],f'{vals[0]:.3f}',
                    f'{vals[1]:.2f}',f'{vals[2]:.2f}',str(round(96*vals[3])) if chat else f'{vals[3]:.4f}'])
        if len(table)!=len(index) or len(tab)!=len(index):raise ValueError('unexpected methods')
        for label,tag in [('Original NVFP4','nv'),('BF16','bf16')]:
            o=result('dev/initial/'+key+'/'+tag)
            table.insert(0,[label,'—',*quality(o),str(round(o['primary']*96)) if chat else f"{o['primary']:.4f}"])
        b.table(['Fit','Sequence','PPL','Agree %','Correct %','Pass / 96' if chat else 'NLL'],table,
                [95,81,69,87,87,87],height=14.75,size=9.4)
    b.para('On Base, shorter windows from more documents gave lower perplexity for every method. Restricting history on the two long documents also helped. On Instruct the generated checks favored full history only at 4.5 bits. The two conditions differ in the treatment of roles at artificial boundaries. The document comparison also changes content, so one draw cannot identify a universal context effect.')

def screens(b):
    b.start('Model development    /    Screening','Can a layer predict a model’s rank?')
    b.para('We joined the layer experiments to the corresponding full-model recipes by code, objective, selector count, weighting and refinement settings. For each recipe we took the geometric mean of the local relative errors. The downstream target is the mean domain NLL on Base and the negative generated success rate on Instruct. Lower values are better on both axes.')
    b.head('Spearman rank correlations across recipes')
    b.note('Cal and Dev identify the data used to measure local error. NLL and Rank identify the full-model development target. Rank uses the primary loss. Average ranks handle ties. These panels exclude the weight-only initializations.')
    table=[]
    detail=[]
    for size,stage,kind in [('135M','round1','Projection'),('135M','horizon','Replay'),('1.7B','transfer','Transfer')]:
        for chat in (False,True):
            key='SmolLM2-'+size+('-Instruct' if chat else '')
            row=result('screen-link-'+key)['screens'][stage]['spearman']
            p=row['fits']
            label=kind+(' · Instruct' if chat else ' · Base')
            table.append([label,p['n'],*[f"{p[s+'_'+target]:.3f}" for s in ('cal','dev') for target in ('nll','primary_loss')]])
            if size=='135M':
                def cell(mode):
                    r=row[mode]
                    x=r['dev_primary_loss']
                    return '—' if x is None else f"{x:+.2f} ({r['n']})"
                detail.append([label,*map(cell,['nv','w4','pair','w2'])])
    b.table(['Screen','Fits','Cal · NLL','Cal · Rank','Dev · NLL','Dev · Rank'],table,[145,45,79,79,79,79])
    b.para('The projection screens covered six local comparisons at 135M. The replay screen followed a refitted block through as many as two additional frozen blocks at three depths. Transfer used sampled rows in six 1.7B projections. The latter missed rare groups whose range dominated the error of the original layout.')
    b.head('Within each code, the ordering was less reliable')
    b.note('Correlation of local development error with the primary loss. Counts in parentheses are matched treatments. A dash indicates fewer than three treatments or a constant rank. The small panels make these descriptive comparisons.')
    b.table(['Screen','NVFP4','4.5 bits','3 bits','2.5 bits'],detail,[154,88,88,88,88])
    b.para('Some pooled correlations largely reflect the separation between rates. For instance, the Instruct replay correlation was 0.82 across 28 fits. Among the seven 2.5-bit fits it was −0.13. Agreement between local error and full-model NLL also exceeded agreement with generated success in both 135M Instruct panels.')
    b.para('The comparisons condition on promotion to a full fit. Trials share target weights, data and initializations. Several recipes can converge to similar or identical outputs after the acceptance checks. We used the screens to prioritize experiments and retained challengers that performed worse locally.')
    reference(b,'135M')
    reference(b,'1.7B')
    b.note('The underlying records in results/screen-link-*.json include each local error, fit identifier, perplexity, teacher agreement, true next-token accuracy and available response scores.')

if __name__=='__main__':
    book=Book('.local/paper-draft/screens.pdf',True)
    for section in (curves,context,screens):section(book)
    book.finish()
