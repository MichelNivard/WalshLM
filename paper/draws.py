"""Calibration draw checks and a census of actual exponent assignments."""
import statistics as st
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM
from .evidence import quality

def average(rows):
    return [f"{st.mean(r[k] for r in rows):.{n}f}" for k,n in
            [('perplexity',3),('agreement_pct',2),('accuracy_pct',2)]]

def draws(b):
    b.start('Calibration    /    Development data','How much depended on the draw?')
    b.para('The first 135M Base run suggested an unusual effect. With 2.5-bit scalar coordinates, increasing the data for the first fit seemed to help, while increasing it for the sequential update hurt. To test that observation we repeated both contrasts on two independent draws. All runs used the original spacing map.')
    d=result('draw-check')
    assert d['seeds']==[1729,3253,5051]
    b.head('Change in mean development NLL on three calibration draws')
    b.note('A point to the right of zero indicates lower NLL with more data. Segments are paired 95% document intervals for a fixed calibration draw. Each triplet, from top to bottom, uses seeds 1729, 3253 and 5051.')
    rows=[]
    for arm in sorted(d['rows'],key=lambda x:(x['mix'],x['mode'])):
        label=('NVFP4' if arm['mode']=='nv' else '2.5 bits')+('  /  post-norm' if arm['mix'] else '  /  raw')
        rows.append((label,arm['draws']))
    dy=41
    for j,(stage,title) in enumerate([('A','Stage A only'),('B','Stage B only')]):
        x0=LEFT+118+j*201
        def coord(x):
            if not -.11<=x<=.07:raise ValueError('axis')
            return x0+(x+.11)*1000
        b.text(x0+90,b.y+9,title,'SansBold',10.3,BLUE,'center')
        y0=b.y+19
        for tick in [-.10,-.05,0,.05]:
            x=coord(tick)
            b.rect(x,y0,.8 if tick==0 else .44,4*dy,INK if tick==0 else RULE)
            b.text(x,y0+4*dy+13,f'{tick:+.2f}' if tick else '0','Sans',8.9,DIM,'center')
        for k,(label,arms) in enumerate(rows):
            if not j:b.text(LEFT,y0+dy*k+23,label,'SansBold',9.4,INK,width=112)
            for i,rec in enumerate(arms):
                logic=rec[stage]
                lo,hi=logic['ci95']
                mid=logic['gain']
                y=y0+dy*k+10*(i+1)
                color=WARM if mid<0 else BLUE
                b.rule(y,coord(lo),coord(hi),color,1.35)
                b.rect(coord(mid)-2,y-2,4,4,color)
    b.y+=4*dy+39
    b.head('Token quality averaged over the three calibration draws')
    tab=[]
    for k,t in [('BF16','bf16'),('Original NVFP4','nv')]:
        tab.append([k,*quality(d['controls'][t]),'—','—'])
    for label,arms in rows:
        abc=[average([arm['records'][i]['quality'] for arm in arms]) for i in range(3)]
        tab.append([label,*abc[0],abc[1][0],abc[2][0]])
    b.table(['1× at both stages','PPL','Agree %','Correct %','A 16× PPL','B 16× PPL'],tab,[135,58,68,72,86,87],height=16)
    b.note('Last two columns increase one stage at a time. PPL is the arithmetic mean of three pooled perplexities. The plot uses equally weighted domain NLLs. Each model saw the same 98,208 development targets. Full per-draw token metrics for all three settings are in results/draw-check.json.')
    b.para('For raw 2.5-bit fitting, the apparent Stage A benefit reversed on both new draws. The Stage B penalty persisted on all three. Using the learned normalization in the objective changed the picture. Either increase then improved both 2.5-bit and NVFP4 fits on all draws. Sampling more documents within one evaluation set cannot measure this source of variation.')

def census(b):
    b.start('Representation    /    Development data','Where did the extra bits go?')
    b.para('An exponent field buys more range at the expense of sign choices. To see which weights benefited, we decoded all 168 projection matrices at 4.5 bits in each 1.7B checkpoint. For each group we divided the RMS of the 32 original BF16 weights by the RMS of the matrix. This ratio uses no calibration data.')
    data=[result('range-census-SmolLM2-1.7B'+s+'-w4') for s in ('','-Instruct')]
    assert all(r['spec']['cuts']==[.5,1.,1.45,2.,4.,8.,16.] for r in data)
    b.head('Groups using an extended spacing, by group-to-matrix RMS ratio')
    rows=[]
    for i,band in enumerate(['Below 0.5','0.5 to 1','1 to 1.45','1.45 to 2','2 to 4','4 to 8','8 to 16','16 and up']):
        values=[r['by_rms'][i] for r in data]
        rows.append([band,*[f'{int(rec[j]):,}' for rec in values for j in (0,2,3)]])
    rows.append(['All groups',*[f"{int(r['totals'][j]):,}" for r in data for j in ['groups','wide_extended','page_extended']]])
    b.table(['Ratio','Base','Wide','Page','Instruct','Wide','Page'],rows,[78,89,61,64,86,62,66],accent=(8,),height=16)
    b.note('Intervals include their lower endpoint. Base and Instruct give group counts within each band. Wide counts extended selector values in the fixed design. Page counts explicit four-bit fields in the dynamic design. Coefficients and total projection bytes remain fixed.')
    common=[int(r['totals']['both_extended']) for r in data]
    b.para(f"Both designs extended the same {common[0]:,} Base groups and {common[1]:,} Instruct groups. The fixed design served the extreme tail. Most extra fields in the dynamic design went to groups between two and four times the matrix RMS. Several smaller groups received one too. The encoding criterion accounts for the error of the available sign patterns.")
    b.head('Decoded weight error and next-token quality')
    rows=[]
    for tag,label in [('bf16','BF16'),('original','Original NVFP4'),('matched','Matched NVFP4'),('legacy','Pilot layout'),('wide','Fixed wide'),('page','Dynamic page')]:
        cells=[]
        for r in data:
            s=r['totals']
            cells.extend([f"{s.get(tag,0)/s['energy']*100:.3f}",*quality(r['controls'][tag])])
        rows.append([label,*cells])
    b.note('The first four numbers on each row describe Base. The last four describe Instruct. Error is the sum of squared weight errors divided by the sum of squared BF16 weights, in percent. Agree and Acc are percentages.')
    b.table(['Fit','Error','PPL','Agree','Acc','Error','PPL','Agree','Acc'],rows,[105,49,49,51,50,51,50,51,50],height=16,size=9)
    b.para('Matched NVFP4 increased weight error while improving the three token metrics on both checkpoints. Wide and page had similar total error and token scores despite their different allocations. Weight error can help locate damaging outliers, but it does not rank these calibrated models reliably.')

def selectors(b):
    b.start('Search    /    Development data','A shorter list can change an answer')
    b.para('The first 135M Instruct trial suggested that keeping just 32 selectors per group for the 3-bit pair code might improve generated responses. Both arms scanned the same initial bank. Only the number of proposals available to the calibration solver changed. Both used one unit of data at each stage and post-norm loss.')
    d=result('selector-count-draws')
    scores=d['rows']
    assert [r['seed'] for r in scores]==[1729,3253,5051]
    fixtures=d['references']
    def format_row(name,r,draw='—'):
        g=r['generated_scores']
        assert not g['constraints'] and not g['memory']
        return [name,draw,*quality(r),str(round(r['primary']*96))]
    b.head('Assistant-token predictions and greedy response checks')
    tab=[format_row('BF16',fixtures['bf16']),format_row('Original NVFP4',fixtures['nv'])]
    for row in scores:
        for label,k in [('Matched NVFP4','matched'),('128 selectors','full'),('32 selectors','short')]:
            tab.append(format_row(label,row[k],str(row['seed'])))
    b.table(['Method','Draw','PPL','Agree %','Correct %','Pass / 96'],tab,[130,65,68,82,82,79],accent=(4,7,10),height=16)
    b.note('All successes came from the 32 rewriting checks. Every model, including BF16, failed all 32 constraint and all 32 memory checks. The score therefore captures a narrow behavior at this size. Matched NVFP4 uses all 126 positive scales at every draw.')
    delta=d['short_minus_full']
    lo,hi=delta['ci95']
    b.head('The initial gain reversed')
    b.para(f"Shortening the list added seven successes on the first draw, then lost nineteen and seven. Across draws, the change in macro score was {100*delta['gain']:+.2f} percentage points (paired 95% interval {100*lo:+.2f} to {100*hi:+.2f}). The interval resamples prompts within each task, holding the three sets of fitted weights fixed.")
    b.para('The largest reversal happened on draw 3253. The 32-selector model had slightly better assistant perplexity but passed only seven checks against twenty-six for the 128-selector fit. A small change in token probabilities can change one greedy choice and every prefix that follows it.')
    b.head('How to use this result')
    b.para('This comparison followed a favorable initial screen and includes that draw. It is exploratory evidence about the instability of model selection. We retain the planned chat criterion, the independent comparison by assistant NLL and the same release draw for every model. Broader claims about behavior require the separate full task suite.')

if __name__=='__main__':
    b=Book('.local/paper-draft/draws.pdf',True)
    draws(b)
    census(b)
    selectors(b)
    b.finish()
