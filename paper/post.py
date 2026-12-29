"""Generate the development narrative and controlled-swap table from published statistics."""
from pathlib import Path
import json

def get(key):
    return json.loads((Path('results')/(key+'.json')).read_bytes())

def triplet(total):
    return [f"{total['perplexity']:.3f}",f"{total['agreement_pct']:.2f}%",f"{total['accuracy_pct']:.2f}%"]

def markdown(head,rows):
    def row(x):
        if len(x)!=len(head):raise ValueError('table width')
        return '| '+' | '.join(map(str,x))+' |'
    return '\n'.join([row(head),row([':---']+['---:']*(len(head)-1)),*map(row,rows)])

def swap(key):
    study=get('range-quality-'+key)
    row,=[r for r in study['rows'] if r['method']=='w4-wide']
    refs=row['references']
    census=get('intervention-census-'+key)
    assert census['extended']==row['ranges']['extended'] and census['gain_changes']==0
    inject,restore=[get('intervention-'+key+'-'+k) for k in ('inject','restore')]
    methods=[('BF16',refs['bf16']),('Original NVFP4',refs['original']),('Matched NVFP4',refs['matched']),
             ('Pilot layout',refs['legacy']),('Pilot with rare groups replaced',inject),
             ('Wide with rare groups reverted',restore),('Full wide fit',row['summary'])]
    n=refs['bf16']['total']['n']
    chat=key.endswith('Instruct')
    head=['4.5-bit development test','Perplexity','BF16 agreement','Next-token accuracy']
    if chat:head+=['Checks passed / 96']
    rows=[]
    for label,record in methods:
        if record['total']['n']!=n:raise ValueError('panel')
        rows.append([label,*triplet(record['total']),*([round(record['primary']*96)] if chat else [])])
    s=inject['comparisons']['pilot']['contrasts']['quality']
    lo,hi=s['interval'][0]
    short='Instruct' if chat else 'Base'
    text=f"""**{short}** · {n:,} targets · {census['extended']:,} groups exchanged

{markdown(head,rows)}

Replacing only the rare groups changed pilot perplexity by {s['estimate'][0]:+.2f}% on {short} (paired 95% interval {lo:+.2f}% to {hi:+.2f}%)."""
    return text,census

def development():
    base,a=swap('SmolLM2-1.7B')
    chat,b=swap('SmolLM2-1.7B-Instruct')
    assert a['extended']==719 and b['extended']==710 and a['groups']==50331648
    overlap=get('range-overlap-1.7B')['counts']['w4-page']['total']
    extra=overlap['right']-overlap['intersection']
    assert extra>0
    data=get('range-changes-SmolLM2-1.7B-Instruct')
    entry,=[r for r in data['rows'] if r['signature']['mode']=='w4-page' and r['signature']['A']==4]
    def successes(field):
        t=entry[field]
        counts=[round(t['generated_scores'][k]*32) for k in ('constraints','memory','rewrite')]
        assert sum(counts)==round(t['primary']*96)
        return counts
    one,four=successes('reference'),successes('fit')
    lo,hi=[round(96*y) for y in entry['contrasts']['baseline']['primary']['ci95']]
    ppl,agree,accuracy=entry['contrasts']['baseline']['quality']['estimate']
    assert ppl<0 and agree>0 and accuracy>0 and one[2]==four[2]==32 and hi<0
    return f"""## A few hundred groups changed the result

On the first attempt to compress SmolLM2-1.7B Base to 4.5 bits per projection weight, the model picked the right next token about 54% of the time on our development text. One change to how we represented numbers brought it to 68.5%. The BF16 model got 68.8%.

The clue was in the output of the first attention block. Six groups of 32 weights accounted for 38% of the squared error in that matrix. Our earlier checks on sampled rows had missed the problem. A narrow scale worked well for typical numbers. It could not reach some of the important ones.

### Why there was room for a different scale

[SeedLM](https://arxiv.org/abs/2410.10714) explored a way to store a seed and a few coefficients, then reconstruct a much larger set of weights. The pilot behind this project used a related idea. Each group gets a 16-bit number that selects a pattern of sign changes and a spacing between representable values. The encoder changes the signs and applies a reversible Walsh transform before rounding. This rotation preserves lengths. Rounding causes the loss.

At 4.5 bits per weight the arithmetic is simple. Thirty-two weights get 144 bits. The rounded coordinates use 128 of them. The 16 remaining bits have to tell the decoder how to interpret them. If a group has a much larger range than usual, how many sign patterns would we give up to represent it better?

We tried two answers.

* **Wide** reserves some of the existing selector values for unusually large scales. Each group occupies exactly the same number of bytes.
* **Dynamic page** lets 32 neighboring groups share the bit budget for their selectors. A group can claim four extra bits for an exponent. The encoder counts the flag, the map of which groups claimed the extra bits and the resulting reduction in selector choices. Each page still occupies a fixed number of bytes, so the GPU can jump directly to it.

The [bit layout](FORMAT.md) includes the accounting at 3 and 2.5 bits. The [related work notes](RELATED.md) cover earlier methods for changing the range, rotating weights and isolating outliers.

![1.7B Instruct development comparison across all three projection budgets](figures/range-1.7B-Instruct.svg)

The same comparison is available for [1.7B Base](figures/range-1.7B-Base.svg), [135M Base](figures/range-135M-Base.svg) and [135M Instruct](figures/range-135M-Instruct.svg).

### A swap that worked on Base and failed on chat

We took the full wide fit and located every group that actually used the extra range. In Base, there were **{a['extended']:,} out of {a['groups']:,}**. That is about {a['extended']*1e6/a['groups']:.0f} per million. We copied only those reconstructed groups into the earlier fit. Then we tried the opposite swap. These two hybrids are diagnostic experiments. Releasing either would require accounting for the extra information needed to identify the swapped groups.

Three numbers answer different questions. Perplexity measures how much probability the model assigns to what came next. Lower is better. Agreement counts how often the top choice matches BF16, including when BF16 was wrong. Accuracy counts how often the top choice matches the next token in the text.

{base}

{chat}

On Base, swapping in a few hundred groups recovered much of the lost quality. On Instruct, that same procedure made perplexity slightly worse. The complete Instruct refit did much better. Changing the first block changes the signal seen by later blocks. Fitting the later blocks with that changed signal is one plausible explanation for the difference. The swap alone cannot establish the cause.

### Why both models need their own fit

The dynamic page encoder assigned extra range to {overlap['left']:,} groups in Base and {overlap['right']:,} in Instruct. It picked the same position in {overlap['intersection']:,} cases. Reusing the Base map would miss {extra:,} positions selected on Instruct. Those decisions use the weights before calibration. The [position counts](results/range-overlap-1.7B.json) distinguish this effect from the later calibration step.

We also tested what happened when the model had to write a reply. On the 1.7B Instruct development panel, the dynamic 4.5-bit model passed {sum(one)} of 96 checks. Quadrupling its calibration sample lowered perplexity by {abs(ppl):.2f}% and raised agreement and accuracy by {agree:.2f} and {accuracy:.2f} percentage points. Successful replies fell to {sum(four)} (paired 95% interval for the change of {lo:+d} to {hi:+d} checks). It lost {one[0]-four[0]} constraint checks and {one[1]-four[1]} memory checks. The panel was small, and some tasks were much easier than others. We kept it separate from the final benchmarks.
"""

if __name__=='__main__':
    dest=Path('.local/paper-draft/development.md')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(development())
    print(dest)
