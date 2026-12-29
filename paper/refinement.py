"""Chat calibration, downstream recovery and extra calibration at 1.7B."""
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM
from .evidence import quality

MODES={'nv':'NVFP4','w4':'4.5 bits','pair':'3 bits','w2':'2.5 bits'}
def chat(b):
    b.start('135M Instruct    /    Development data','Which tokens should guide the fit?')
    b.para('We refitted the Instruct weights from scratch with the same raw residual loss and 8,192 input tokens per stage. The first four rows change the training sequences. The remaining rows use the same rendered dialogues as the first row and change which positions influence the loss.')
    d=result('chat-ablation')
    index={(r['mode'],r['condition']):r for r in d['rows']}
    categories={'dialogue':'Dialogue','prose':'Prose','mixture':'Equal mixture','teacher':'Teacher replies',
        'assistant':'Assistant only','hybrid':'Hybrid','boundaries':'Turn boundaries','attention':'Attention','shuffled':'Shuffled'}
    if len(index)!=len(categories)*len(MODES):raise ValueError('incomplete ablation')
    rows=[]
    for field,name in categories.items():
        obs=[index[m,field] for m in MODES]
        c=obs[0]['counts']
        assert all(r['counts']==c and r['counts']['input_tokens']==8192 for r in obs)
        rows.append([name,f"{c['assistant_tokens']:,}",f"{c['supervised']:,}",*[str(round(r['fit']['primary']*96)) for r in obs]])
    b.head('Generated successes among 96 prompts')
    b.table(['Calibration','Reply','Active',*MODES.values()],rows,[121,64,63,70,69,55,64],accent=[0])
    b.note('Reply counts assistant content tokens. Active counts input positions with a positive loss weight. All 8,192 positions contribute under uniform weighting. The shifted alternatives give the final position of each dialogue zero weight. Boundary emphasis sets the weight for predictors of the first token and the end marker to two.')
    ref=d['references']
    b.note('Original NVFP4 passed '+str(round(ref['original']['primary']*96))+' checks. BF16 passed '+str(round(ref['bf16']['primary']*96))+'. NVFP4 in the table is the matched fit for each row.')
    b.head('Assistant perplexity, teacher agreement (%) and next-token accuracy (%)')
    tab=[]
    for field,name in categories.items():
        fits=[index[m,field]['fit'] for m in MODES]
        tab.append([name,*[' / '.join(quality(r)) for r in fits]])
    b.table(['Calibration','NVFP4 fit','4.5 bits','3 bits','2.5 bits'],tab,
            [95,103,103,102,103],accent=[0],height=15.8,size=8.75)
    b.note('Reference triplets in the same order. Original NVFP4    '+' / '.join(quality(ref['original']))+'      BF16    '+' / '.join(quality(ref['bf16'])))
    b.para('At 3 bits, assistant-only weighting gained 11.46 points on generation [4.17, 17.71] while increasing perplexity by 3.66% [2.94%, 4.39%]. At 2.5 bits, attention weighting beat uniform weighting by six checks. It beat the shuffled control by three, with a paired interval from zero to seven successes. These first-draw comparisons involve a strong floor on constraints and memory.')

def recovery(b):
    b.start('135M    /    Development data','What survived a longer replay?')
    b.para('We started from each post-normalization 1× fit. At each layer we proposed new packed codes for the output and down projections together. We differentiated through one or three blocks, with an additional arm that also propagated a teacher KL term through the frozen suffix. Accepted proposals had to decrease the measured calibration objective after decoding.')
    for chat in [False,True]:
        key='SmolLM2-135M'+('-Instruct' if chat else '')
        d=result('recovery-'+key)
        if d['partial'] or len(d['rows'])!=12:raise ValueError('recovery panel')
        b.head('Instruct    /    Change in generated successes' if chat else 'Base    /    Reduction in NLL, nats')
        rows=[[text,'—','—',*quality(d['references'][code]),'—'] for code,text in [('bf16','BF16'),('original','Original NVFP4')]]
        for r in d['rows']:
            assert len(r['trials'])==30
            fit=r['fit']
            trial=r['contrasts']['precursor']['primary']
            effect=f"{round(trial['gain']*96):+d}" if chat else f"{trial['gain']:+.5f}"
            label='3 + KL' if r['kl'] else str(r['window'])
            rows.append([MODES[r['mode']],label,len(r['accepted']),*quality(fit),effect])
        b.table(['Method','Blocks','Accepted','PPL','Agree %','Correct %','Change'],rows,
            [86,57,70,61,76,80,76],height=13.45,size=9.1)
    b.note('Accepted counts layers out of 30. The depth is clipped at the end of the network. A positive change favors recovery. All arms use the same precursor within a checkpoint and method. The KL arm uses coefficient 0.1 and every 32nd calibration position. Both NVFP4 files were unchanged by this arm.')
    b.para('With three blocks and no KL term the 3-bit Base fit gained 0.00225 nats [0.00111, 0.00339]. Instruct lost two successes. Adding KL to replay gave three more successes than the Instruct precursor, with a paired interval from zero to seven. The fit accepted changes at only two layers.')

def scaling(b):
    b.start('1.7B Base    /    Development data','More data helped most at the lowest rate')
    b.para('We advanced one range design at each rate on the first development draw. We then enlarged both calibration stages from 8,192 to 32,768 tokens. The fixed wide design advanced at 4.5 and 3 bits and the dynamic design at 2.5 bits. The NVFP4 controls received exactly the same increase in data.')
    data=result('range-changes-SmolLM2-1.7B')
    fits={r['signature']['mode']:r for r in data['rows']}
    order=['w4-wide','pair-wide','w2-page']
    names=['4.5 fixed','3 fixed','2.5 dynamic']
    assert set(fits)==set(order) and fits['w2-page']['matched']==fits['pair-wide']['matched']
    b.head('Perplexity change when both stages used four times the data')
    b.note('Negative values indicate improvement. Each horizontal interval uses 20,000 paired document resamples. The two NVFP4 rows use raw and post-normalization loss respectively.')
    pairs=[(n,fits[m]['contrasts']['baseline']) for m,n in zip(order,names)]
    pairs.extend((label,fits[m]['control_change']) for m,label in zip(order,['NVFP4 raw','NVFP4 post']))
    def pos(t):
        if not -8<=t<=0:raise ValueError('scaling range')
        return RIGHT-59+41*t
    for i in (-8,-6,-4,-2,0):
        b.rect(pos(i),b.y,.65,114,RULE if i else INK)
        b.text(pos(i),b.y+128,str(i)+'%','Sans',9,DIM,'center')
    for j,(label,row) in enumerate(pairs):
        q=row['quality']
        lo,hi=q['interval'][0]
        x=q['estimate'][0]
        y=b.y+11+j*23
        col=BLUE if j<3 else WARM
        b.text(LEFT,y+3,label,'SansBold',10,col)
        b.rule(y,pos(lo),pos(hi),col,1.8)
        b.rect(pos(x)-2.5,y-2.5,5,5,col)
        b.text(RIGHT,y+3,f'{x:.2f}%','SansBold',9.4,col,'right')
    b.y+=143
    b.head('The full-model trade-off on 98,208 targets')
    rows=[]
    for k,label in [('bf16','BF16'),('original','Original NVFP4')]:
        ref=data['controls'][k]
        rows.append([label,'—',*quality(ref),'—'])
    for k,label in zip(order[:2],['Matched NVFP4 raw','Matched NVFP4 post']):
        row=fits[k]
        rows.append([label,quality(row['reference_matched'])[0],*quality(row['matched']),'—'])
    for k,label in zip(order,names):
        row=fits[k]
        gap=row['contrasts']['matched']['quality']['estimate'][0]
        rows.append([label,quality(row['reference'])[0],*quality(row['fit']),f'{gap:+.2f}%'])
    b.table(['Method','1× PPL','PPL','Agree %','Correct %','PPL gap'],rows,[141,64,59,80,86,76],height=17)
    b.note('PPL, agreement and accuracy refer to 4× fits or the unchanged references. The gap is relative to the 4× matched control. At 4.5 bits we used the raw objective. The 3-bit and 2.5-bit methods share a post-normalization control.')
    b.para('At 2.5 bits the dynamic fit gained an extra 0.0572 nats [0.0481, 0.0665] over the gain from giving the matched control more data. Even after this improvement, its perplexity was 22.72% higher than that control’s [20.71%, 24.96%]. Only the 4.5-bit fit led both NVFP4 references on all three measures.')
    b.note('These contrasts are conditional on selection and one calibration draw. The data effect is measured within the advancing design. This experiment does not estimate an interaction between data amount and range design.')

if __name__=='__main__':
    b=Book('.local/paper-draft/refinement.pdf',True)
    for section in (chat,recovery,scaling):section(b)
    b.finish()
