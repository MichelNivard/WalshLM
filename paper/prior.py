"""Short literature review and linked primary references."""
from html import escape
from .typeset import Book,read,BLUE,LEFT,RIGHT,H

def context(b):
    b.start('Related work','Which part of the representation matters?')
    b.para('The motivating question in SeedLM [1] is how many useful weight vectors a decoder can recover from a small generator state and a few coefficients. We investigate a related trade-off in SmolLM2 [2]. Once we have paid for the choice of a full-rank basis, how many of those same bits should instead describe the range of the weights?')
    b.head('Rotation and the cost of choosing signs')
    b.para('QuIP# [3] uses randomized Hadamard transforms with lattice codes. HIGGS [4] combines Hadamard preprocessing and optimized grids. Data-dependent signs also have precedent in SignRot [5] and Greedy Hadamard Alignment [6]. ThinQuant [7] studies learned rotations. Our choice varies across adjacent groups in the same row. This gives many independent decisions but prevents applying one rotation to the input and reusing it for every output channel.')
    b.para('An orthogonal transform preserves Euclidean distances exactly before quantization. The argument for a random projection preserving distances after dimension reduction does not bound the error from clipping coordinates or snapping them to a finite grid. We measure the latter effects on the same weights and held-out activations.')
    b.head('Reconstruction and sensitivity')
    b.para('GPTQ [8] uses second-order information to compensate for rounding. AQLM [9] sums codebook entries at low rates. We revisit a discrete group selector using the full activation second moment. The sequential residual target can differ from the product of the current inputs and the original weights. HAWQ [10], SpQR [11] and Seed-Q [12] motivate the separate tests of matrix sensitivity, rare outliers and the information recoverable from a selector.')
    b.head('Which bits pay for scale?')
    b.para('LLM-FP4 [13] examines exponent allocation and clipping. QLoRA [14] compresses quantization constants themselves. AdaMX [15] varies precision recovery across blocks at a fixed equivalent width. Here the coefficient format stays fixed. Neighboring groups share a header, and the number of Walsh sign patterns available in each group depends on how many exponents that header must encode. This is a specific layout and test of a broader idea. We make no priority claim for adaptive scaling.')
    b.head('What the comparisons establish')
    b.para('Microscaling results depend on interactions between format and fitting procedure [16]. We therefore keep both the original and treatment-matched NVFP4 [17] controls. FLUTE [18] motivates separate measurement of lookup and multiplication costs. Work on uncertainty under compression [19] motivates examining teacher margins as well as correctness. We use IFEval [20] and a local variant of MT-Bench [21] to probe behavior beyond common-prefix predictions.')

def sources(b):
    refs=read('paper/references.json')
    if len(refs)!=21 or len(set(x[-1] for x in refs))!=21:raise ValueError('citations')
    for start,end in ((0,11),(11,21)):
        b.start('References    /    Primary sources',f'References {start+1}–{end}')
        b.note('Titles link to the original papers or to the format specification. Preprints are identified by their arXiv numbers. Findings from the present experiments are reported separately.')
        for i in range(start,end):
            name,title,link=refs[i]
            if not link.startswith('https://'):raise ValueError('source URL')
            if i:b.rule(b.y-1)
            label=('arXiv '+link.rsplit('/',1)[1] if 'arxiv.org/' in link else
                   'NAACL 2025 · 2025.naacl-long.543' if 'aclanthology.org/' in link else 'NVIDIA Developer')
            b.text(LEFT,b.y+12,f'[{i+1}]   '+name,'SansBold',10.4,BLUE,width=290)
            b.text(RIGHT,b.y+12,label,'Sans',9.4,BLUE,'right',209)
            b.y+=18
            previous=b.y
            b.para(escape(title),size=11.2,leading=13.8,space=9)
            b.c.linkURL(link,(LEFT,H-b.y+7,RIGHT,H-previous+17),relative=0,thickness=0)
            b.y=max(previous+31,b.y)
        if end==21:
            b.note('Data revisions and hashes are listed in configs/inputs.json, configs/data-files.json, configs/chat-eval.json and configs/judge.json. The project includes the exact task adapter and instructions for rebuilding the prompt comparison with the upstream code.')

if __name__=='__main__':
    b=Book('.local/paper-draft/prior.pdf',True)
    context(b)
    sources(b)
    b.finish()
