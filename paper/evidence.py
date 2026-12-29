"""Development sections. Values are read from the independently fitted checkpoints."""
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM

def quality(d):
    t=d['total'] if 'total' in d else d
    return [f"{t['perplexity']:.3f}",f"{t['agreement_pct']:.2f}",f"{t['accuracy_pct']:.2f}"]

def swap(book):
    book.start('Mechanism    /    Development data','What changed when the range widened?')
    book.para('The first 1.7B Base fit exposed a poor assumption about scale. In the first attention output matrix, the largest weight was nearly 82 times the root mean square (RMS) weight. Six groups accounted for 38% of the fitted weight error. A small random sample of rows had missed this failure.')
    book.para('We refitted the entire 4.5-bit model with a wider range. Then we decoded both models and exchanged only groups using an extended spacing in the new fit. This makes four combinations of two states. A swap is a diagnostic intervention with an externally supplied mask. Only the complete fits qualify for the storage comparison.')
    for chat in [False,True]:
        key='SmolLM2-1.7B'+('-Instruct' if chat else '')
        study=result('range-quality-'+key)
        row=next(z for z in study['rows'] if z['method']=='w4-wide')
        refs=row['references']
        census=result('intervention-census-'+key)
        assert census['extended']==row['ranges']['extended'] and census['gain_changes']==0
        inject,restore=[result('intervention-'+key+'-'+k) for k in ('inject','restore')]
        methods=[('BF16',refs['bf16']),('Original NVFP4',refs['original']),('Matched NVFP4',refs['matched']),
                 ('Pilot layout',refs['legacy']),('Pilot with wide groups',inject),
                 ('Wide with pilot groups',restore),('Full wide fit',row['summary'])]
        n=methods[0][1]['total']['n']
        assert all(m['total']['n']==n for _,m in methods)
        group='Instruct' if chat else 'Base'
        book.head(f"{group}    /    {n:,} targets    /    {census['extended']:,} extended groups")
        header=['Model state','PPL','Agree %','Correct %','Pass / 96']
        rows=[[name,*quality(m),str(round(m['primary']*96)) if chat else 'n/a'] for name,m in methods]
        book.table(header,rows,[190,70,80,82,84],accent=(6,),height=15.4)
        rel=inject['comparisons']['pilot']['contrasts']['quality']
        lo,hi=rel['interval'][0]
        book.note(f"Other changed groups numbered {census['ordinary_changes']:,} of {census['groups']:,} total. Injecting only the extended groups changed pilot perplexity by {rel['estimate'][0]:+.2f}% (paired 95% interval {lo:+.2f}% to {hi:+.2f}%).")
    book.head('Why the two directions matter')
    book.para('On Base, replacing a few groups recovered much of the loss. On Instruct, the same operation raised perplexity. Reverting the groups in the new fit hurt both models. The estimated benefit depends on which reconstruction surrounds the substituted weights. Sequential calibration changes that surrounding reconstruction.')
    book.note('Seed 1729. Both fits used 8,192 calibration tokens per stage and raw residual loss. PPL denotes perplexity. Agree measures BF16 top-1 agreement. Correct measures observed next-token accuracy. Instruct counts assistant content only. Pass sums exact generated successes across the three development tasks.')

def calibration(book):
    book.start('Calibration    /    Development data','Separating the two uses of calibration data')
    book.para('The earlier study enlarged the sequential fit while keeping the first fit at eight windows. We varied both. Stage A fits the seven projection matrices to their local teacher targets. Stage B adjusts the attention output and MLP down projections in sequence, using the activations of the compressed student. Each unit contains 8,192 input tokens.')
    book.para('The four corners below cross one and sixteen units. A positive effect means improvement. For Base it is a decrease in mean development negative log likelihood (NLL) in nats. For Instruct it is an increase in the number of generated successes out of 96. Effects in the last column include the interaction between stages.')
    for chat in (False,True):
        key='SmolLM2-135M'+('-Instruct' if chat else '')
        data=result('trajectory-'+key)
        assert data['cross_complete']
        book.head(('135M Instruct    /    Successes gained' if chat else '135M Base    /    Reduction in NLL'))
        rows=[]
        for label,name in [('bf16','BF16'),('nv','Original NVFP4')]:
            rows.append([name,*quality(data['reference'][label]),'n/a','n/a','n/a'])
        for z in data['groups']:
            label={'nv':'Matched NVFP4','w4':'4.5-bit','pair':'3-bit','w2':'2.5-bit'}[z['mode']]
            name=label+(' · post' if z['mix'] else ' · raw')
            effects=[z['A']['1-16']['gain'],z['B']['1-16']['gain'],z['joint_gain']['gain']]
            gains=[f'{round(v*96):+d}' if chat else f'{v:+.4f}' for v in effects]
            rows.append([name,*quality(z['corners']['16-16']['quality']),*gains])
        book.table(['Method','PPL','Agree %','Correct %','A only','B only','Both'],rows,
            [132,52,66,73,61,61,61],height=15.4,size=9.35)
    book.note('PPL, agreement and accuracy describe the 16×, 16× fit for each treatment. Effects compare with its own 1×, 1× fit. Raw measures residual error. Post applies the learned downstream RMS normalization. References have no fitted data axes. Both Walsh fits and NVFP4 controls use the same calibration sequences within a cell.')
    book.para('The raw 2.5-bit Base fit is an important exception to a simple data-scaling story. More data at the first stage helped. At the second stage alone it hurt. Applying the learned normalization changed both the magnitude and the direction of the second-stage effect. On Instruct the signs also depend on how the responses are assessed.')

def layout(book):
    book.start('Representation    /    Equal storage','How much space does a scale deserve?')
    book.para('Take 32 consecutive weights within an output row. Write H for the orthonormal Walsh–Hadamard matrix of order 32, D for a diagonal matrix of signs chosen by the selector, and g for the RMS of the source projection. If z is the vector of decoded coordinates and s is a spacing, the reconstructed column vector is')
    book.formula('w_hat = g s D H z           H[i,j] = (-1)^popcount(i AND j) / sqrt(32)')
    book.para('The transform preserves Euclidean lengths before rounding. It cannot guarantee that the transformed weights lie near the grid. A selector changes the orientation of that grid as well as its spacing. The calibration metric further changes which errors matter. An independently chosen sign pattern also limits when a runtime can reuse a transformed activation across rows.')
    book.head('Coefficient storage per 32 weights')
    book.table(['Representation','Selector bits','Code bits','Bytes'],[
        ['NVFP4, two 16-weight blocks','16 scale bits','128','18'],
        ['Scalar, 32 four-bit coordinates','16','128','18'],
        ['Pairs, 16 five-bit symbols','16','80','12'],
        ['Scalar, 32 two-bit coordinates','16','64','10'],
        ['D4, eight eight-bit symbols','16','64','10'],
        ['D4, eight nine-bit symbols','8','72','10']],[225,115,91,75],height=17.4)
    book.note('All rows add a four-byte FP32 gain for each matrix. The 1.7B models have 168 such gains and 50,331,648 groups. The charged totals are 905,970,336, 603,980,448 and 503,317,152 bytes for the three rates. Container metadata, alignment and the tied embedding are additional costs.')
    book.head('Two ways to widen a range')
    book.para('The fixed-width design reassigns three quarters of the selector values at the coarsest spacing. Twelve larger steps span a factor of sixteen. A group can reach a wider spacing by giving up sign choices there. Every original spacing remains available.')
    book.para('The dynamic layout pools 512 selector bits over 32 neighboring groups. A one-bit marker identifies a page with explicit exponents. A bitmap locates the groups, and each selected group gets four extra bits. The remaining selector bits are spread across all groups as evenly as possible. For each count of marked groups the encoder selects those with the greatest error reduction.')
    book.head('Example page with eight explicit exponents')
    x=LEFT
    y=book.y
    for label,bits,color in [('Header',33,WARM),('Selectors',447,BLUE),('Exp.',32,INK)]:
        w=bits/512*506
        book.rect(x,y,w,22,color)
        book.text(x+w/2,y+14.5,bits,'SansBold',9.3,'#FFFFFF','center')
        x+=w
    book.y+=29
    book.note('The marker and bitmap use 33 bits. Selectors occupy 447 bits and exponents use 32 bits. Coefficients follow the fixed 64-byte header. The total page size stays fixed at each rate, so random access needs no offset table. Without extensions the marker costs one bit, leaving 511 for selectors.')

if __name__=='__main__':
    book=Book('.local/paper-draft/mechanism.pdf',True)
    layout(book)
    calibration(book)
    swap(book)
    book.finish()
