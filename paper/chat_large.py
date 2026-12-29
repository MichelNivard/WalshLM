"""Large Instruct follow-ups. Every row has an explicit, same-treatment NVFP4 comparison."""
from .typeset import Book,result
from .evidence import quality

def count(t):return str(round(96*t['primary']))

def cases(data):
    for mode,name in [('w4-page','4.5 page'),('pair-page','3 page'),('w2-wide','2.5 wide')]:
        rows=[x for x in data['rows'] if x['signature']['mode']==mode]
        assert len(rows)==3 and all(x['reference']==rows[0]['reference'] and
            x['reference_matched']==rows[0]['reference_matched'] for x in rows)
        yield name,'1× chat',rows[0]['reference'],rows[0]['reference_matched'],None
        for a,w,p,label in [(4,'uniform',False,'4× chat'),(1,'hybrid',False,'Hybrid'),(1,'uniform',True,'Prose')]:
            r,=[r for r in rows if all(r['signature'][k]==v for k,v in
                dict(A=a,B=a,weighting=w,prose=p).items())]
            yield name,label,r['fit'],r['matched'],r

def dialogues(b):
    b.start('1.7B Instruct    /    Development data','Better token scores, fewer replies passed')
    d=result('range-changes-SmolLM2-1.7B-Instruct')
    assert d['development'] and d['seed']==1729
    b.para('After screening the two layouts on the first calibration draw, we kept one per budget. With the Instruct teacher and weights held fixed, we changed the amount of calibration at both stages, the weight on dialogue positions, or the source of the text. Each column pair compares the candidate with the same treatment in NVFP4. Both the hybrid and prose fits use 8,192 input tokens at each stage.')
    b.head('Assistant perplexity / BF16 agreement (%) / next-token accuracy (%)')
    tab=[]
    count_diff={}
    for layout,arm,fit,match,row in cases(d):
        t='—'
        if row:
            q=row['contrasts']['baseline']['primary']
            lo,hi=[round(x*96) for x in q['ci95']]
            delta=round(q['gain']*96)
            assert delta==int(count(fit))-int(count(row['reference']))
            t=f'{delta:+d} [{lo:+d}, {hi:+d}]'.replace('+0','0')
            count_diff[layout,arm]=delta
        tab.append([layout,arm,' / '.join(quality(fit)),count(fit),' / '.join(quality(match)),count(match),t])
    b.table(['Layout','Fit','Candidate','Pass','NVFP4 fit','Pass','Change [95%]'],tab,
        [63,55,111,39,111,39,88],accent=[0,4,8],height=18,size=8.9)
    ref=d['controls']
    b.note('Pass counts successes out of 96. Change compares the candidate to its 1× chat row using 20,000 paired resamples within families. A dash marks the baseline. Both lower rates use the same normalized objective, so they share a 4.5-bit NVFP4 fit. The 4.5-bit page fit uses the raw objective.')
    b.note('Original NVFP4    '+' / '.join(quality(ref['original']))+'    ·    '+count(ref['original'])+
        ' passed.        BF16    '+' / '.join(quality(ref['bf16']))+'    ·    '+count(ref['bf16'])+' passed.')
    assert count_diff['4.5 page','4× chat']==-6 and count_diff['3 page','Prose']==5
    b.head('Generation can change even when agreement improves')
    b.para('At 4.5 bits, quadrupling both calibration samples improved all three token measures. Yet the model passed three fewer constraints and recalled three fewer facts. All 32 rewrites passed on both fits. With 3-bit pages, the 1× and 4× dialogue fits and the hybrid each passed 36 checks. The 4× model passed four constraints and no memory checks. The hybrid passed four memory checks and no constraints.')
    b.head('The calibration source affects the two formats differently')
    row,=[r for name,label,fit,match,r in cases(d) if (name,label)==('3 page','Prose')]
    diff=row['paired_interaction']
    delta,lo,hi=[round(x*96) for x in [diff['gain'],*diff['ci95']]]
    b.para(f'At 3 bits the prose fit passed five more checks than the dialogue fit, with an interval spanning zero. Its matched NVFP4 control lost {delta-5} checks. The difference in these two changes was {delta} checks [{lo}, {hi}]. This exploratory interaction uses the same prompts that informed selection. It cannot establish an advantage on new tasks. We retained the dialogue requirement for release.')

def transfer(b):
    b.start('1.7B Instruct    /    Development data','Is a variable scale budget worth the bits?')
    b.para('The Base winner differed from the layout first chosen for dialogue at all three rates. This created a useful comparison. We transferred only the Base recipe and fitted new Instruct weights from the same dialogue draw. The two sets of recipes differ only in how groups share the scale budget. The fixed-size wide selector is the reference here.')
    d=result('scale-transfer')
    assert d['seed']==1729 and d['split']=='development'
    b.head('Dynamic page minus wide selector')
    rows=[]
    for r in ('4.5','3','2.5'):
        for amount in ('1','4'):
            e=d['rates'][r]['effects'][amount]
            q=e['quality']
            counts=e['counts']
            v,w,x=q['estimate']
            lo,hi=q['interval'][0]
            rows.append([r+'  /  '+amount+'×',f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]',f'{w:+.2f}',f'{x:+.2f}',
                str(counts['only_page']),str(counts['only_wide']),str(counts['both'])])
    b.table(['Bits / fit','PPL change % [95%]','Agree','Correct','Page only','Wide only','Both'],
        rows,[62,131,55,61,73,75,49],accent=[1,3,5],height=18.5,size=9)
    b.note('Negative favors pages for perplexity. Positive favors pages for agreement and true next-token accuracy, in percentage points. The last three columns count successes unique to one layout or common to both on the same 96 prompts. Intervals use 20,000 paired resamples of conversations.')
    b.head('The two layouts on the larger calibration draw')
    data=result('range-changes-SmolLM2-1.7B-Instruct')
    tab=[]
    def add(name,t):tab.append([name,*quality(t),count(t)])
    for name,tag in [('BF16','bf16'),('Original NVFP4','original')]:add(name,data['controls'][tag])
    for i,r in enumerate(('4.5','3','2.5')):
        info=d['rates'][r]
        from_base=info['transfer']
        other=info['chat_followup']
        source=result('choices/SmolLM2-1.7B')['methods'][r]['signature']
        assert from_base==source['mode']
        alt,=[z for z in data['rows'] if z['signature']['mode']==other and z['signature']['A']==4]
        if i<2:add('NVFP4 '+('raw' if i==0 else 'norm'),alt['matched'])
        # Resolve the actual transfer ID through the paired public report.
        a=result('dev/fitted/SmolLM2-1.7B-Instruct/'+info['first_draw_runs']['4'][from_base.split('-')[1]])
        for key,z in sorted([(from_base,a),(other,alt['fit'])],reverse=True):
            add(r+' '+key.split('-')[1],z)
    b.table(['Calibration at 4×','PPL','Agree %','Correct %','Pass / 96'],tab,[157,71,91,93,94],
        height=15.4,accent=[1],size=9.4)
    b.note('All token comparisons use reference assistant content. Raw matches 4.5 bits, norm matches 3 and 2.5 bits. The BF16 and original NVFP4 models are unchanged.')
    b.para('At 3 bits the page layout passed four additional prompts with 1× calibration. The two 4× layouts passed exactly the same prompts. At 2.5 bits and 4× calibration, pages raised perplexity by 1.04% and reduced agreement by 0.34 points. The largest gains over the original layout came from making the range wide enough. These results give no general reason to prefer a variable allocation.')

if __name__=='__main__':
    b=Book('.local/paper-draft/chat_large.pdf',True)
    dialogues(b)
    transfer(b)
    b.finish()

