"""Independent dialogue selection and transfer from the corresponding Base checkpoint."""
from .typeset import Book,result
from .choices import method,mean_metrics,brief,RATES
from .evidence import quality

def label(x):
    return {'w4':'fixed','w2':'fixed','pair':'fixed','nv':'NVFP4 fit'}.get(x['mode'],x['mode'].split('-')[-1])

def settings(s):
    if s['mix'] not in (0.,1.):raise ValueError('objective')
    return f"{s['A']} / {s['B']} "+('norm' if s['mix'] else 'raw')

def dialogues(b):
    b.start('Instruct    /    Development decisions','Which fits kept their dialogue scores?')
    b.para('The primary measure gives equal weight to constraints, rewriting and memory. Each family has 32 items. Expressing the mean as successes out of 96 makes clear how few replies can separate two fits. We used the same prompts across draws and averaged over draws before applying the paired rule.')
    for size,n in [('135M',3),('1.7B',2)]:
        key='SmolLM2-'+size+'-Instruct'
        d=result('choices/'+key)
        assert len(d['seeds'])==n and d['split']=='development'
        b.head(f'{size}    /    {n} calibration draws')
        rows=[]
        for tag,title in [('bf16','BF16'),('nv','Original NVFP4')]:
            t=result('dev/initial/'+key+'/'+tag)
            rows.append([title,'—',*quality(t),f"{t['primary']*96:.0f}",'—'])
        controls=list(dict.fromkeys([d['methods'][r]['match'] for r in RATES]+['strongest']))
        lookup={}
        for tag in controls:
            t=method(d,tag)
            k=d['methods'][tag]['signature_id']
            if k not in lookup:lookup[k]=(chr(65+len(lookup)),t)
        for letter,t in lookup.values():
            stats=t['summary']['primary']
            title='NVFP4 '+letter+(' *' if t is method(d,'strongest') else '')
            rows.append([title,settings(t['signature']),*mean_metrics(t),f"{stats['mean']*96:.1f}",f"{stats['sd']*96:.1f}"])
        accent=[1,len(rows)]
        for rate in RATES:
            t=method(d,rate)
            z=t['summary']['primary']
            c=lookup[d['methods'][d['methods'][rate]['match']]['signature_id']][0]
            rows.append([brief(t)+' ('+c+')',settings(t['signature']),*mean_metrics(t),
                f"{z['mean']*96:.1f}",f"{z['sd']*96:.1f}"])
        b.table(['Method','A / B loss','PPL','Agree %','Correct %','Pass / 96','SD'],rows,
            [108,85,54,69,72,72,46],height=16.2,size=9.1,accent=accent)
    b.note('Within each table the letter identifies the matching NVFP4 fit. An asterisk marks the selected NVFP4 control. A and B use multiples of 8,192 input tokens. Raw and norm refer to the residual objective. Pass and SD give the mean and sample standard deviation over calibration draws. The 135M 2.5-bit comparison uses attention weighting. Its separate strongest NVFP4 comparison uses 0.01 damping and 0.1 shrinkage. Token scores use assistant content.')
    b.head('Why compare with a second decision?')
    b.para('On the smaller checkpoint, a score near 32 often meant success on rewriting alone. At 1.7B, different combinations of good and bad replies could yield the same count. We therefore also retain the fit selected by assistant NLL. The next comparison uses the release draw for all recipes, including the transferred settings.')

def gain(d):
    if d.get('identical'):return 'same fit'
    val=d['primary']
    lo,hi=val['ci95']
    def number(x):return f'{round(x*96):+d}' if round(x*96) else '0'
    return f'{number(val["gain"])} [{number(lo)}, {number(hi)}]'

def comparison(b,size):
    key='SmolLM2-'+size
    src=result('transfer')
    assert src['seed']==1729 and src['draws']==20000 and src['development']
    panel=src['panels'][key]
    assert panel['key']==key+'-Instruct'
    b.start(size+' Instruct    /    Controlled transfer','What transferred from Base?')
    b.para('Transfer keeps the Base recipe and fits new selectors and codes to the Instruct weights with a new chat teacher. Chat uses the independently selected dialogue recipe. NLL gives the alternative selected only by assistant loss. All three use seed 1729. The right-hand column subtracts the displayed row’s pass count from the chat choice.')
    rows=[]
    def append(title,v,setup,contrast):
        rows.append([title,setup,*quality(v),str(round(v['primary']*96)),contrast])
    for tag,title in [('bf16','BF16'),('nv','Original NVFP4')]:
        v=result('dev/initial/'+panel['key']+'/'+tag)
        append(title,v,'—','—')
    highlights=[1]
    for r in RATES:
        tr=panel['rates'][r]
        for tag,title in [('transferred','Base'),('chat','Chat'),('nll','NLL'),('matched_chat','Match')]:
            m=tr['signatures'][tag]
            rid=tr['runs'][tag]
            v=result('dev/fitted/'+panel['key']+'/'+rid)
            assert v['artifact']==tr['artifacts'][tag]
            if tag=='chat':highlights.append(len(rows))
            name=r+' '+title+' · '+label(m)
            append(name,v,settings(m),gain(tr['contrasts'][tag]) if tag!='chat' else '—')
    b.table(['Rate and recipe','A / B loss','PPL','Agree %','Correct %','Pass','Chat gain [95%]'],rows,
        [114,75,47,63,64,43,100],height=17,size=8.9,accent=highlights)
    b.note('Pass is the number of successes on 96 development prompts. Brackets give paired bootstrap intervals over items within each family, conditional on this draw. Same fit means identical run identifiers. Match is the treatment-matched NVFP4 control for the chat choice. All three sets of matches are in the transfer table.')
    if size=='135M':
        b.head('The smallest budget exposed a failure to repeat')
        b.para('The attention-weighted 2.5-bit fit passed ten more checks than the Base transfer. Subtracting the improvement of its own matched control leaves seven [1, 13]. But this fit passed no checks on either later draw. Even the much smaller release-draw gap from the NLL choice offers little reason to expect a reliable gain.')
        b.para('At 3 bits the first draw favored the chat fit by 17 checks over the NLL alternative. The difference shrank to fewer than eight when averaged over three draws. The NLL choice had lower assistant perplexity on average.')
    else:
        b.head('Transferring the procedure was often competitive')
        b.para('At 4.5 and 3 bits the Base transfer and NLL selection led to the same Instruct fits. At 2.5 bits, dialogue selection and NLL agreed instead. Moving from the transferred page format to the wide layout gained one success at that rate. The estimate is sensitive to individual prompts.')
        b.para('At 4.5 bits the selected chat recipe used one quarter as many input tokens per stage as the Base transfer. Its three extra successes become four [−2, 11] after subtracting the change in the matched NVFP4 controls. Both intervals concern only the first draw.')
    b.head('What the comparison can establish')
    b.para('These results measure a choice of procedure, holding the Instruct weights fixed. The Base choice had no access to the dialogue scores. The chat and NLL choices both used the development set shown here, so any advantage on these examples may overstate the benefit on new conversations.')
    b.para('The transfer report also subtracts the change in each recipe’s own matched control. This comparison discounts improvements that NVFP4 could obtain from the same change in objective or data budget. Where recipes coincide there is only one observation.')

def small(b):comparison(b,'135M')
def large(b):comparison(b,'1.7B')

if __name__=='__main__':
    b=Book('.local/paper-draft/dialogue.pdf',True)
    dialogues(b)
    small(b)
    large(b)
    b.finish()
