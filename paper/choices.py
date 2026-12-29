"""Development winners and calibration stability on the independent draws."""
from .typeset import Book,result
from .evidence import quality

RATES=['4.5','3','2.5']
def mean_metrics(trial):
    return [f"{trial['summary'][k]['mean']:.{n}f}" for n,k in
        [(3,'perplexity'),(2,'agreement_pct'),(2,'accuracy_pct')]]

def method(d,label):
    return d['replicates'][d['methods'][label]['signature_id']]

def brief(t):
    name=t['signature']['mode']
    if name=='nv':return 'NVFP4 fit'
    return t['rate']+' '+dict(wide='wide',page='page',fixed='fixed')[name.split('-')[1] if '-' in name else 'fixed']

def bases(b):
    b.start('Base    /    Development decisions','Which recipes survived a change of draw?')
    b.para('The small and large models chose different layouts at every rate. At 135M all three used fixed-width selectors from the original range. At 1.7B, 4.5 and 3 bits used the extended range within a single selector. The 2.5-bit winner split the selector budget dynamically within each page. The two higher rates still store a separate selector for every group.')
    for size,mult,n in [('135M',16,3),('1.7B',4,2)]:
        key='SmolLM2-'+size
        d=result('choices/'+key)
        assert len(d['seeds'])==n and d['split']=='development'
        b.head(f'{size}    /    {n} calibration draws with {mult*8192:,} input tokens per stage')
        rows=[]
        for tag,title in [('bf16','BF16'),('nv','Original NVFP4')]:
            t=result('dev/initial/'+key+'/'+tag)
            rows.append([title,*quality(t),'—','—'])
        for label in ('matched','matched-3',*RATES):
            t=method(d,label)
            x=t['signature']
            assert x['A']==x['B']==mult and x['mix']==float(label not in ('4.5','matched'))
            if label in RATES:
                assert d['methods'][label]['match']==('matched' if label=='4.5' else 'matched-3')
                name=brief(t)
                z=t['paired_primary_gain']
                lo,hi=z['ci95']
                value=f"{z['gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            else:
                name='NVFP4 '+('raw' if label=='matched' else 'norm')
                if t is method(d,'strongest'):name+=' *'
                value='—'
            rows.append([name,*mean_metrics(t),f"{t['summary']['perplexity']['sd']:.4f}",value])
        b.table(['Method','PPL','Agree %','Correct %','PPL SD','NLL gain vs fit [95%]'],rows,
            [110,54,67,69,62,144],accent=[1,4],height=16.8,size=9.1)
    b.note('The first three measurements are arithmetic means across calibration draws for fitted rows. SD is the sample standard deviation over those draws. BF16 and original NVFP4 need no draw. The asterisk marks the development-selected NVFP4 treatment. Raw is the 4.5-bit match and norm the match at both lower rates.')
    b.note('NLL gain is the reduction in mean domain loss relative to the treatment-matched fit in nats. Positive favors WalshLM. Intervals use 20,000 paired resamples of development examples after averaging the same draws. These intervals describe variation among examples conditional on the fitted models.')
    b.head('The two lower rates trade quality for space')
    b.para('Both 4.5-bit winners improved all three token measures over the matched fit. Both lower rates lost on all three. The 2.5-bit fits varied most across draws, particularly on the small model. Two or three draws provide only a rough indication of sensitivity. We used the prespecified first draw for each locked test, keeping these repeat results separate.')

if __name__=='__main__':
    b=Book('.local/paper-draft/choices.pdf',True)
    bases(b)
    b.finish()

