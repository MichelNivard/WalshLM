"""Storage denominators, operand loads and CPU numerical checks."""
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM
from .screens import reference
from .evidence import quality

def storage(b):
    b.start('Deployment    /    Storage denominators','How many bits are in the file?')
    b.para('The size of a checkpoint depends on which weights it compresses. We counted the bytes in the seven projections in every layer, including all matrix scales, and divided their total bit count by the corresponding number of weights. The last two columns instead count every byte of the file, including the container, per unique model parameter. A shared input and output embedding counts once.')
    for size in ('135M','1.7B'):
        a,c=[result('storage/development/SmolLM2-'+size+suffix) for suffix in ('','-Instruct')]
        b.head(f"{size}    /    {a['projection_weights']:,} projection weights in {a['unique_parameters']:,} parameters")
        modes=[('bf16','Source BF16'),('original','Original NVFP4'),('w4-page','Dynamic 4.5'),
            ('pair-page','Dynamic 3'),('w2-page','Dynamic 2.5')]+[(name,name) for name in
            ('Q2_K','Q3_K_M','Q4_K_M','IQ2_S','IQ3_XXS','IQ4_NL')]
        tab=[]
        for i,(tag,label) in enumerate(modes):
            kind='safetensors' if i<5 else 'gguf'
            x,y=[d['rows'][tag][kind] for d in (a,c)]
            if x['projection_bytes']!=y['projection_bytes']:raise ValueError('variant coverage')
            tab.append([label,'ST' if i<5 else 'GGUF','BF16' if i<5 else x['embedding_type'],
                f"{x['projection_bpw']:.4f}",f"{x['file_bpw']:.4f}",f"{y['file_bpw']:.4f}"])
        b.table(['Method','File','Embedding','Projection','Base all','Chat all'],tab,[123,57,79,85,78,84],
                accent=[1],height=14.9,size=9)
        reference(b,size)
    b.note('ST is the weights file in safetensors format. Fixed and dynamic blocks have the same payload. Quality strips show original NVFP4 development scores. Storage alone has no prediction metric. The per-file audit separates metadata and padding from tensor bytes.')
    b.para('At width 576 the standard Q2_K export used Q4_0 for 180 of 210 matrices. Both lower IQ exports used IQ4_NL for those same 180 shapes. At 1.7B the IQ projection rates were within 0.024 bits of the target rates. The IQ runs retained BF16 embeddings and used input statistics from 8,192 calibration tokens per checkpoint.')

def movement(b):
    b.start('Deployment    /    Packed operations','Where does the extra work go?')
    b.para('One HIP wave decodes 32 weights across 32 lanes. Each lane unpacks a coordinate. Five exchange and add or subtract steps implement a signed Walsh transform. Each lane rounds the reconstructed weight to BF16 and contributes to the dot product. The signs generally differ across rows, so a single transformed activation cannot serve all output rows.')
    b.head('One token and many tokens stress different operations')
    b.para('For a short request we compared one, two and four waves per output row. Multiple waves split the input channels and then reduce partial sums. For prefill we compared the original wave with two tiles. Each tile stages 32 rows of decoded weights and 32 or 64 input vectors in local memory, then accumulates matrix products with BF16 operands and FP32 accumulators.')
    d=result('hip-source-traffic')
    rows=d['rows']
    assert len(rows)==135 and all(r['exact_output'] for r in rows)
    panel={(r['mode'],r['variant']):r for r in rows if r['batch']==128}
    b.head('Packed operand reads for 128 tokens    /    MiB before caching')
    b.note('A synthetic projection with 96 output rows and 2,048 inputs. Each label at left identifies a decoder. Both NVFP4 references share the first decoder. The file column counts the packed groups once, in KiB.')
    tab=[]
    for mode,label in [('nv','Original NVFP4'),('w4','Fixed 4.5'),('w4-page','Dynamic 4.5'),
                       ('pair','Fixed 3'),('pair-page','Dynamic 3'),('w2','Fixed 2.5'),('w2-page','Dynamic 2.5')]:
        obs=[panel[mode,t] for t in (0,3,4)]
        assert all(r['input']==2048 and r['output']==96 for r in obs)
        z=[r['packed']['requested_bytes'] for r in obs]
        assert z[0]==4*z[1]==8*z[2]
        tab.append([label,f"{obs[0]['packed']['allocated_bytes']/1024:.0f}",*[f'{x/2**20:.3f}' for x in z]])
    b.table(['Layout','File KiB','Wave','32 × 32','32 × 64'],tab,[136,76,94,100,100],accent=[0])
    reference(b,'1.7B')
    b.note('The quality strip is a development reference. Synthetic matrices have no language scores. Read counts come from a separate instrumented build that counts per-lane requests to the packed bytes and input elements. It omits the gain, shared constants and counter stores. All 135 instrumented outputs equaled their uninstrumented counterparts.')
    b.para('Page decoding reads the mask and computes the number of earlier extended groups to find the selector. At 3 bits the original wave requests more packed data for a dynamic page than it does for the 4.5-bit fixed format. Tiling cuts these requests eightfold and the activation requests from 96 to 3 MiB. Broadcast, cache reuse and compiler optimization can all reduce the physical traffic.')
    d=result('traffic-counter-busy')
    assert d['copy_verified'] and not d['passes_sanity']
    b.note('A hardware counter sanity check during concurrent work reported zero reads for verified 128 MiB copies. We exclude those counters. The instrumentation measures requests in source code. It cannot establish DRAM bandwidth or a corresponding speed ratio.')

def arithmetic(b):
    b.start('Deployment    /    Numerical checks','Tracing a confident prediction change')
    d=result('drift-SmolLM2-135M-pair-page')
    vals=d['comparisons']
    w=d['weights']
    assert w['maximum']==0 and w['count']==106168320
    b.para('One CPU integration test triggered the predeclared margin alarm. The dynamic 3-bit Base model changed its prediction at position 18 even though its decoded BF16 reference had a gap of 0.875 between the two largest logits. The threshold was 0.5. We traced the difference in three steps on a fixed sequence of 96 development positions.')
    b.head('1    Check each decoded weight')
    b.para('We decoded the GGUF projection bytes through a separate CPU reader and compared them with the unpacked PyTorch weights. All 106,168,320 values were identical. This check covers matrix order, the page mask, sign choices, group spacing and matrix scales.')
    b.head('2    Change the arithmetic while preserving the values')
    b.para('We evaluated the same tensors as dense BF16 in PyTorch, dense FP32 in PyTorch and a dense GGUF in llama.cpp. Expanding BF16 values to FP32 exactly preserves them. Each dense run provides a control for a different source of numerical variation in the packed llama.cpp result.')
    labels={'packed-vs-bf16':'Packed vs PyTorch BF16','native-vs-bf16':'Dense GGUF vs PyTorch BF16',
        'fp32-vs-bf16':'PyTorch FP32 vs BF16','packed-vs-native':'Packed vs dense GGUF',
        'packed-vs-fp32':'Packed vs PyTorch FP32'}
    rows=[]
    for k,label in labels.items():
        r=vals[k]
        rows.append([label,f"{100*r['relative_rms']:.3f}%",str(r['top1_changes']),str(r['margin_over_half'])])
    b.table(['Same 3-bit weights','Logit RMS','Flips','Margin > 0.5'],rows,[218,98,78,112],accent=[0,4],height=19.5)
    reference(b,'135M')
    b.note('RMS is relative to the second implementation in each row. This is a numerical test on a short sequence. The strip gives the full development panel for the original reference.')
    b.head('3    Compare which predictions changed')
    assert all(any(v['offset']==18 and v['teacher_margin']==.875 for v in vals[k]['flips']) for k in list(labels)[:3])
    assert not vals['packed-vs-fp32']['flips']
    b.para('All three alternatives to PyTorch BF16 flipped position 18. The other four differences between the packed result and PyTorch BF16 occurred at exact BF16 ties. Packed llama.cpp agreed with dense FP32 on all 96 predictions, although the logits differed. These observations support an arithmetic explanation for this case. They cannot rule out other causes elsewhere.')
    b.note('The deployed checks compare each runtime against the same decoded weights and retain margins for changes. A BF16 disagreement can correct a mistake or introduce one. Identical predictions alone would also leave the probability of the observed token undetermined.')

if __name__=='__main__':
    b=Book('.local/paper-draft/systems.pdf',True)
    for section in (storage,movement,arithmetic):section(b)
    b.finish()
