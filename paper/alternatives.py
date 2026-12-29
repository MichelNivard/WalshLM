"""Development ablations of projection-level and within-group rate allocation."""
from collections import Counter
import math
from .typeset import Book,result
from .screens import reference
from .evidence import quality

KEYS=['SmolLM2-135M','SmolLM2-135M-Instruct']
TITLES=['Base','Instruct']

def allocation(b):
    b.start('135M    /    Development data','Should entire matrices change rate?')
    b.para('A fixed three-bit budget can buy extra precision in one projection by taking it from another. We started with the 1× post-normalization pair fit. For each of 210 matrices we measured the change in NLL after substituting its 2.5-bit or 4.5-bit counterpart, leaving the other matrices alone. The comparison used six Base windows or ten Instruct conversations.')
    b.para('A multiple-choice knapsack minimized the sum of these changes subject to the exact byte limit. We charged one tag byte per matrix, wrote the stream, decoded it again and checked every projection. We then measured all substitutions together, first on the same examples and then on the rest of the development set.')
    first=[]
    second=[]
    details=[]
    attention=[]
    for title,key in zip(TITLES,KEYS):
        d=result('allocation-'+key)
        src=result('source-'+key)
        choices=d['picks']
        high=[k.split('.')[-2] for k,v in choices.items() if v=='w4']
        attention.append((sum(x in ('k_proj','v_proj') for x in high),len(high)))
        assert Counter(choices.values())==d['distribution']
        assert len(choices)==d['tag_bytes']==src['projections']
        total=len(choices)+sum(d['bytes_by_matrix'][name][m] for name,m in choices.items())
        assert total==d['payload']<=src['budget_bytes'][1] and sum(d['weights'].values())==src['weights']
        assert math.isclose(8*total/src['weights'],d['projection_bits'])
        r=d['selection_nll']
        weights=[d['weights'][m]/src['weights']*100 for m in ['w2','pair','w4']]
        first.append([title,*[f'{s:.1f}' for s in weights],f"{r['pair']:.4f}",
            f"{r['predicted']:.4f}",f"{r['actual']:.4f}",f"{d['intervention_seconds']/60:.1f}"])
        obs=d['development_holdout']
        c=d['paired']['pair']
        assert c['draws']==20000 and c['columns'][0]=='ppl_change_pct'
        assert math.isclose(c['estimate'][0],100*(obs['mixed']['total']['perplexity']/obs['pair']['total']['perplexity']-1))
        lo,hi=c['interval'][0]
        details.append(f"{title} {c['estimate'][0]:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
        second.append(obs)
    b.head('Choosing the allocation')
    b.table(['Panel','2.5 %','3 %','4.5 %','Initial','Predicted','Actual','Minutes'],first,
            [73,48,48,48,62,81,73,73],size=9.6,height=18.5)
    b.note('The first three numbers give the percentage of weights assigned to each rate. The next three give selection NLL in nats. Minutes cover one-at-a-time interventions. Both streams used 39,807,258 bytes including 210 tags, or 2.99956 bits per projection weight.')
    b.para(f"Keys and values received {attention[0][0]} of the {attention[0][1]} high-rate assignments on Base and {attention[1][0]} of {attention[1][1]} on Instruct. These projections are small. Their share of the bytes is much smaller than their share of the assignments. The allocation files list each decision and its measured NLL change.")
    b.head('Replaying the combination on other examples')
    rows=[]
    for k,title in [('bf16','BF16'),('original','Original NVFP4'),('matched','NVFP4 fit'),('pair','Uniform 3'),('mixed','Mixed rates')]:
        rows.append([title,*quality(second[0][k]),*quality(second[1][k])])
    b.table(['Method','B PPL','Agree %','Correct %','I PPL','Agree %','Correct %'],rows,
            [108,58,65,76,58,65,76],size=9.4,height=18.5,accent=[1,4])
    b.note('B and I denote Base and Instruct. These rows exclude the examples used to choose the allocation. Mixed versus uniform perplexity change with paired 95% intervals was '+', '.join(details)+'. All rows use the same restricted samples within each checkpoint.')
    b.head('The direction changed on both panels')
    b.para('The combined model improved NLL on both selection samples, though by less than the sum of the isolated gains. On the other examples, perplexity rose in both cases. Base next-token accuracy increased even as agreement fell. This small selection sample gave little evidence for choosing a global allocation this way. The group-range experiments use a separate rule based on the weights.')

def levels(b,selected=True):
    b.start('135M    /    Layer experiments','Can the low-rate fit inherit a selector?')
    b.para('A 4.5-bit selector already specifies the signs of a transform. We tried to reuse that choice when only three or two and a half bits per weight are available. The comparison uses 32 fixed output rows from Q and down at three depths. The measure is squared output error relative to the BF16 projection, averaged geometrically across the six matrices.')
    b.head('One pass with the full activation second moment')
    rows=[]
    pilots=[]
    for title,key in zip(TITLES,KEYS):
        d=result('low-rate-pilot-'+key)
        pilots.append(d['means'])
        for label,record in [('Pilot',d)]+([('Chosen',result('low-rate-selected-'+key))] if selected else []):
            if label=='Chosen':assert record['pin']['high_rate']==result('choices/'+key)['methods']['4.5']['runs']['1729']
            means=record['means']
            for rate,mode in [('3','pair'),('2.5','w2')]:
                vals=[means[mode+' '+m+'-sweep']['dev'] for m in ('direct','signs','cascade')]
                assert math.isclose(vals[0],pilots[-1][mode+' direct-sweep']['dev'],abs_tol=1.e-7)
                rows.append([title,label,rate,*[f'{100*v:.3f}' for v in vals],f"{100*means['nv direct-sweep']['dev']:.3f}"])
    b.table(['Model','4.5 fit','Rate','Direct','Signs','Cascade','NVFP4 fit'],rows,
            [76,65,50,73,74,85,83],height=16.8,size=9.3)
    b.note('Error in percent on development activations. Direct searches at the target rate. Signs starts with inherited selectors and re-encodes the source weights. Cascade starts from the decoded higher-rate reconstruction. Every pass uses the same low-rate shortlist for its rate. The NVFP4 fit uses all 126 scales. Model-level token metrics do not apply to row samples.')
    better=sum(float(row[3])<min(float(row[4]),float(row[5])) for row in rows)
    b.para(f'Direct initialization had lower error than either inherited start in {better} of {len(rows)} comparisons. The pilot donor used 8,192 tokens at both stages and the raw objective. The chosen donor is the development winner at 4.5 bits on the release draw. Changing the precision changes the available coordinates and their spacing even with the same signs.')
    b.head('Could extra bits encode a residual?')
    b.para('Starting from two-bit scalar coordinates, a shared sign can shift each pair or quartet by a quarter step. We optimized the primary codes under each shift. For pairs a 16-bit selector and 16 correction bits give three bits per weight. For quartets both fields shrink to eight bits, giving two and a half bits per weight.')
    sub=[]
    for title,z in zip(TITLES,pilots):
        def error(name):return f"{100*z[name]['dev']:.3f}"
        sub.append([title,*map(error,['scalar-16 none','scalar-16 residual','pair direct','scalar-8 none',
            'scalar-8 residual','w2 direct','nv direct'])])
    b.table(['Panel','No shift','Pairs','Pair code','No shift','Quartets','Scalar','Orig. NV'],sub,
            [70,62,51,70,62,68,60,63],size=9,height=17.6)
    b.note('Weight-only starts, measured on the same activations. Each no-shift column removes the correction field that follows. Pair code and scalar are the respective 3-bit and 2.5-bit references. Pair shifts reduced error relative to omitting the field. Quartet shifts fell short of the scalar reference on both panels.')
    reference(b,'135M')

if __name__=='__main__':
    b=Book('.local/paper-draft/alternative.pdf',True)
    allocation(b)
    levels(b,False)
    b.finish()
