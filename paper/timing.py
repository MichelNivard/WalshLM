"""Event timing results and sensitivity analysis for the two packed backends."""
from .typeset import Book,result
from .screens import reference

def kernels(b):
    b.start('Deployment    /    Tile selection','Which kernels changed?')
    b.para('Each comparison uses one RX 7900 XT with the other idle. We profiled the ten supported competition layouts at each of seven distinct projection shapes. Synthetic operands let us test every layout and shape with the same number of input rows. The profiles cover packed linear operations only. Language quality is inapplicable to a random matrix.')
    b.head('Eleven rounds per shape, layout and input length')
    b.para('We randomized the order of the implementations within a round. After three warm-up launches, pairs of GPU events measured elapsed time between successive launches. Each round contributed one median, over 32 launches in HIP or 24 in Triton at lengths 1 and 4, and over six launches in both at length 128. Event gaps can include time waiting for the host to feed the device.')
    b.para('A replacement needed a median at least 5% lower and a win in at least eight rounds. We chose the fastest qualifying implementation, retaining the original when none qualified. The reference was the single-wave implementation in HIP and version 2 in Triton. The latter uses tiles of 16 input rows, 16 outputs and four groups along the reduction dimension.')
    x=result('kernel-sensitivity')['runtimes']
    rows=[]
    for arch in ['hip','triton']:
        for length in ('1','4','128'):
            r=x[arch]['groups'][length]
            assert r['n']==70
            rows.append(['HIP' if arch=='hip' else 'Triton',length,str(r['changed']),str(r['unchanged_all_omissions']),
                f"{r['median_ratio']:.2f}×",f"{r['median_omitted']:.2f}×"])
    b.table(['Runtime','Length','Changed','Stable','Profile','Omitted'],rows,[99,72,81,75,82,97],height=18,accent=[2,5])
    reference(b,'135M')
    reference(b,'1.7B')
    b.note('Each row pools 70 cases including the original NVFP4 decoder. Changed counts replacements. Stable counts cases where omitting any one round preserves the choice. Ratios divide reference time by selected time, taking the median across cases. Quality strips use development data.')
    b.head('How sensitive were the choices to one timing round?')
    b.para('We repeated the decision with each round removed in turn, retaining the 5% criterion and requiring eight of ten wins. For each shape and layout, we took the median of the eleven times from the held-out rounds with their own choices. The last column uses those medians. These rounds share clocks, code and caches. This sensitivity check cannot establish a speedup for new prompts.')
    test=[result('dispatch-'+k)['rows'] for k in ('hip','triton')]
    assert all(len(rr)==210 and all(t['matches_probe'] for t in rr) for rr in test)
    e,f=[max(t['oracle']['relative_rms'] for t in rr) for rr in test]
    b.note(f'With fresh operands, all 420 deployed calls matched the chosen probe exactly. Maximum error relative to an independent dense product was {100*e:.4f}% in HIP and {100*f:.3f}% in Triton, by relative RMS.')
    tiles=x['hip']['groups']['128']['counts'].get('4',0)
    b.para(f'The HIP kernel that stages 64 input vectors won {tiles} of the 70 cases at length 128. For long prompts the runtime uses the length-128 choice. Intermediate lengths other than four fall back to the respective reference except at one token, which has its own table. The timing study below measures the resulting policy in the complete models.')

if __name__=='__main__':
    b=Book('.local/paper-draft/timing.pdf',True)
    kernels(b)
    b.finish()

