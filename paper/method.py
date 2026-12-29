"""Reproduction and fit procedures. Direct links use the pinned sources listed in the repository."""
from .typeset import Book,result,LEFT,RIGHT,BLUE,DIM
from .evidence import quality

def history(b):
    b.start('Reproduction    /    135M','From pseudorandom bases to signed Walsh')
    b.para('SeedLM [1] asks whether a small code can regenerate a useful basis for a group of weights. Our implementation of its four-bit configuration considers all 65,535 nonzero 16-bit generator states. Each produces an eight-by-three matrix. A pseudoinverse gives three real coefficients. We encode a shared exponent and three signed four-bit integers, spending 32 bits for eight weights.')
    b.para('We use the exponent rule printed in version 2, the floor of log base two of the maximum coefficient magnitude, clipped to [−8, 7]. Ties round to even. This is a local implementation of a paper control. The model family, projection coverage and evaluation differ from the original experiment. The Walsh pilot instead chooses among square, full-rank transforms. Each choice sets both signs and quantizer spacing.')
    b.head('Checking the historical pilot')
    cpu=result('replay-cpu')['rows']
    gpu=result('replay-cuda-0')['rows']
    assert len(cpu)==len(gpu)==6
    assert all(r['mismatches']==r['hit_changes']==r['max_abs_loss_delta']==0 for r in cpu)
    changed=[r['mismatches'] for r in gpu]
    b.para('The recorded regeneration matched all five tables byte for byte, including 2,268 paired contrasts. Weight reconstruction checked 1,260 distinct matrix hashes across 16 recipes. For six representative models, an independent CPU replay matched every recorded prediction, correctness indicator and loss in one 1,023-target window.')
    b.para(f"On the same window, native ROCm BF16 replay changed {min(changed)} to {max(changed)} top tokens per model, including {changed[0]} for BF16 itself. Operation ordering and reduced-precision accumulation affect close decisions. We keep the 49,104-target historical panel separate and use a common backend for the new decoded comparison.")
    b.head('Development scores before activation-aware fitting')
    records=[]
    for chat in [False,True]:
        key='SmolLM2-135M'+('-Instruct' if chat else '')
        for tag,name in [('bf16','BF16'),('nv','Original NVFP4'),('seedlm','SeedLM · 4 bits'),
                         ('w4','Walsh · 4.5 bits'),('pair','Walsh · 3 bits'),('w2','Walsh · 2.5 bits')]:
            d=result('dev/initial/'+key+'/'+tag)
            assert d['total']['n']==(61070 if chat else 98208)
            records.append([('Instruct' if chat else 'Base')+'    /    '+name,*quality(d),
                str(round(96*d['primary'])) if chat else 'n/a'])
    b.table(['Checkpoint and representation','PPL','Agree %','Correct %','Pass / 96'],records,
            [201,70,78,79,78],height=16.1)
    b.note('Each variant has its own teacher and weights. Base covers 98,208 plain-text predictions. Instruct covers 61,070 assistant-content predictions and 96 separately generated responses. The weight-only controls use no activation data. Matched NVFP4 enters with the fitted treatments.')
    b.para('At the lower rates a weight-only search can leave the model unable to complete the simplest checks. These rows answer how much activation data contributes only when paired with subsequent fits at the same rate and on the same weights.')

def calibration_loss(b):
    b.start('Method    /    Student reconstruction','Fitting a compressed residual stream')
    b.para('For a projection with d inputs and m outputs, stack n student activations as X and store the weights W as m rows of length d. Let R denote the incoming residual where applicable, T the clean teacher target, and E the error. Let D be a diagonal matrix of nonnegative position weights, with s equal to their sum.')
    b.formula("E = R + X W^T − T     H = X^T D X / s     G = E^T D X / s")
    b.para('The objective is the weighted sum of squared output errors divided by s. Updating one row j by a vector v changes one output column of E by Xv. Expanding the square gives an exact quadratic difference for real-valued linear arithmetic. For a block I of input coordinates only the corresponding entries are required.')
    b.formula('change = 2 G[j,I] v + v^T H[I,I] v       G[j,:] += v^T H[I,:]')
    b.para('Updating G after each move accounts for errors correlated across blocks. Centering X would discard the contribution of the mean activation. We accumulate the uncentered products in chunks, converting FP32 matrix products to FP64 for summation. A diagonal approximation and weight-space MSE are separate controls.')
    b.head('Two streams, two stages')
    b.para('Stage A fits Q, K, V, attention output, gate, up and down to local teacher outputs. Stage B runs the compressed attention on the actual student input, compares the resulting residual with the clean teacher, and adjusts the output projection. After recomputing that update, it repeats the process for the MLP down projection. The resulting student state becomes the next block’s input.')
    b.para('The raw residual objective propagates the linear quadratic above. The normalized objective uses the actual learned RMSNorm gains at the next boundary, including the final model norm in the last block. Its local quadratic is an approximation. Proposed changes are checked against the decoded BF16 computation. We also evaluate a mixture of raw and normalized losses.')
    b.head('Matching the weight-only NVFP4 control')
    b.para('The original encoder sets the matrix gain to the maximum absolute weight divided by 2,688, with a value of one for all-zero matrices. For each block of 16 weights it stores a positive E4M3FN scale and rounds each E2M1 value to nearest even. Matched fitting starts from 126 positive finite scale choices and the corresponding nearest values. The format stays fixed.')
    b.para('A matched pair uses the same sequences, teacher, objectives, optimization stages and passes. Each student processes its own compressed activations. Matching cannot make NVFP4 a three-bit or a two-and-a-half-bit representation. Its extra storage is part of the trade-off.')
    b.note('Implementation references include walshlm/fit.py, train.py and ratefit.py. The release includes the full byte specification, deterministic table generators, tie fixtures and projection-level tests.')

def search(b):
    b.start('Engineering    /    1.7B','Scaling the discrete search')
    b.para('Both large checkpoints have width 2,048, MLP width 8,192 and 24 transformer layers. The seven projections per layer contain 1,610,612,736 weights altogether. The original weights cover 50,331,648 groups of 32. Testing all 65,536 selector values therefore represents 3,298,534,883,328 group–selector pairs per rate.')
    b.para('The search computes transformed coordinates in tiles. It reuses intermediate work where the sign candidates coincide across rates and retains 128 candidates per group. These are transient optimization data. Signed choices in the fitted model require just one stored selector per group, or the dynamic page layout.')
    b.head('Completed scans on the workstation')
    rows=[]
    for name in ['Base','Instruct']:
        key='SmolLM2-1.7B'+('-Instruct' if name=='Instruct' else '')
        d=result('search-complete-'+key)
        assert d['coverage']==dict(groups=50331648,matrices=168)
        assert set(d['bytes_by_mode'].values())=={12*2**30}
        rows.append([name,'128',f"{sum(d['bytes_by_mode'].values())/2**30:.0f}",
            f"{d['peak']/2**30:.2f}",f"{d['seconds_timed']/60:.1f}",f"{d['seconds_including_restarts']/60:.1f}"])
    b.table(['Variant','Kept','Index GiB','Peak GiB','Timed min','Elapsed min'],rows,
            [105,49,82,82,90,98],height=20)
    b.note('Index size covers all three rates for one checkpoint. Peak is the reported allocation during search. Elapsed time includes restarts and storage work. The two jobs used different shard sizes and ran alongside other work. These are cost records, unsuitable for attributing speed differences to the checkpoints.')
    b.head('Why the search is exhaustive')
    b.para('Restricting the search to one quarter of the masks retained only about one quarter of the exhaustive winners on the stratified check. We kept the full scan. Persisting the best 128 candidates as unsigned 16-bit indices costs 12 GiB per rate and checkpoint. The activation-aware pass reads the relevant slice for the current projection.')
    b.para('Candidate quality is assessed separately from selector recall. A different selector can have nearly identical weight error, and similar weight errors can hide large differences in output error. We evaluate final byte streams rather than inferring downstream accuracy from a local ranking.')
    b.head('Which groups receive a new search?')
    b.para('In the fixed-width range treatment we rescreen groups above 1.45 times the matrix RMS, with any magnitude above five times the matrix RMS, or with a reassigned top selector. In the dynamic version we test extended pages if a group exceeds twice the matrix RMS, a weight exceeds seven times that RMS, or the reduced first selector is unavailable.')
    b.para('We propose an exponent by rounding three times the log base two of group RMS divided by matrix RMS, clipped to integers from one through sixteen. Zero denotes the unextended case. The page comparison optimizes the marked set for these proposals under an additive error objective. The exponents remain fixed during activation fitting.')
    b.note('These rules were set using development diagnostics. The search over pages does not claim global optimality over possible exponent values or a network-level loss.')

if __name__=='__main__':
    b=Book('.local/paper-draft/method.pdf',True)
    history(b)
    calibration_loss(b)
    search(b)
    b.finish()
