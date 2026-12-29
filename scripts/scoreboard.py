"""Build the common-prefix benchmark page from a consistent set of verified rows."""
from pathlib import Path
import argparse,math
from scripts.token_audit import inspect
from scripts.audit_lock import LOCK,RATES
from scripts.quality_tables import read,require,ident,digest,DATA,KEYS

OUT=Path('BENCHMARKS.md')
REFS=['bf16','original']
PHASES=['original','matched',*RATES,'complete']
def order(decision):
    out=[]
    for tag in [*REFS,'matched',*RATES,'strongest',*sorted(decision['methods'])]:
        if tag in out:continue
        if tag not in REFS:
            control=decision['methods'][tag]['match']
            if control and control not in out:out.append(control)
        out.append(tag)
    return out

def title(name,entry):
    if name=='bf16':return 'BF16'
    if name=='original':return 'Original NVFP4'
    if name=='strongest':return 'Selected NVFP4'
    if name.startswith('matched'):return 'NVFP4 fit'
    method=entry['mode']
    return method+(' (NLL)' if name.startswith('nll-') else '')

def board(key,lock,through):
    storage=read(DATA/'storage'/'deployment'/(key+'.json'))
    require(storage['freeze']==ident(lock),'storage digest')
    frozen=lock['boards'][key]
    path=DATA/'choices'/(key+'.json')
    require(digest(path)==frozen['decision'],'selection')
    decision=read(path)
    entries=frozen['methods']
    partial=through!='complete'
    names=order(decision)
    if partial:
        names=names[:names.index(through)+1]
    stats,_=inspect(key,'main',lock,partial)
    n=stats['bf16']['total']['n']
    lines=['## '+key.replace('SmolLM2-','').replace('-Instruct',' Instruct')+(' Base' if not key.endswith('Instruct') else ''),'',
           f"{n:,} "+('assistant-content' if key.endswith('Instruct') else 'plain-text')+
           f" targets. [Selection]({path}) · [Storage](results/storage/deployment/{key}.json)",'',
           '| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    seen={}
    codes={}
    for name in names:
        require(name in stats,'unfinished label '+key+' '+name)
        entry=entries[name]
        file=storage['rows'][name]['safetensors']
        h=entry['hashes']['model.safetensors' if name=='bf16' else 'packed.safetensors']
        require(file['sha256']==h and file['projection_bytes']==entry['projection_bytes'],'storage source')
        require(math.isclose(file['file_bpw'],8*file['file_bytes']/storage['unique_parameters']),'file rate')
        require(math.isclose(file['projection_bpw'],8*file['projection_bytes']/storage['projection_weights']),'payload rate')
        if name.startswith('matched'):codes[name]=chr(65+len(codes))
        alias=seen.setdefault(h,name)
        if alias!=name:
            require(name=='strongest' and alias in codes,'unexpected alias')
            continue
        t=title(name,entry)
        match='—'
        if name in codes:
            t+=' '+codes[name]
            if entries['strongest']==entry:t+=' ★'
        elif name not in REFS and name!='strongest':
            match=codes[decision['methods'][name]['match']]
        elif name=='strongest':t+=' ★'
        r=stats[name]['total']
        link=f'results/quality/{key}/decoded/main/{name}.json'
        lines.append(f"| [{t}]({link}) | {match} | {file['projection_bpw']:.4f} | {file['file_bpw']:.4f} | "
            f"{r['perplexity']:.5f} | {r['agreement_pct']:.2f}% | {r['accuracy_pct']:.2f}% |")
    return [*lines,'']

def page(through):
    lock=read(LOCK)
    lines=['# Locked token benchmarks','',
        'Each model sees the same reference history as its checkpoint’s BF16 teacher and predicts the token that follows. '
        'Agreement counts predictions shared with the teacher. Correct counts predictions that match the observed token. '
        'Perplexity (PPL) is the exponential of pooled token loss. Instruct scores exclude user messages, role headers and turn terminators.','',
        'All rows use the frozen artifacts decoded to BF16. File bits count the complete Safetensors file per unique parameter. '
        'Projection bits include the matrix gains. The [format description](FORMAT.md) gives exact payload sizes. '
        'Apparent equality after rounding can hide a small size difference.','']
    if through!='complete':
        lines+=['**Partial results.** This snapshot includes only comparisons completed at all four checkpoints through '
                 +('original NVFP4' if through=='original' else 'the first matched NVFP4 control' if through=='matched' else through+' bits')
                 +'. Additional runs and paired intervals are pending.','']
    if through!='original':
        lines+=['Each letter denotes one matched NVFP4 treatment within a checkpoint. ★ identifies the validation-selected NVFP4 treatment when present. '
                'An NLL row is the Instruct alternative selected for assistant loss alone. Exact duplicate labels share a row.','']
    for k in ('SmolLM2-1.7B','SmolLM2-1.7B-Instruct','SmolLM2-135M','SmolLM2-135M-Instruct'):
        lines+=board(k,lock,through)
    lines+=['## Verify the numbers','',
        'The [study lock](configs/locked.json) commits the split checksums, selections and model bytes. '
        'Each linked file gives counts and per-item statistics. The checks below use the Python standard library.','',
        '~~~bash','python3 -m scripts.audit_lock','python3 -m scripts.token_audit'+('' if through=='complete' else ' --partial'),
        'python3 -m scripts.scoreboard --verify --through '+through,'~~~','']
    if through=='complete':
        lines+=['See the [intervals](results/quality-comparisons.csv), [absolute scores](results/quality-main.csv) '
                'and [domain, context and secondary panels](results/quality-breakdown.csv). Intervals use 20,000 paired resamples '
                'of documents or conversations. The [repeat table](results/calibration-repeats.csv) measures sensitivity to calibration draws separately.','',
                'Run `OPENBLAS_NUM_THREADS=1 python3 -m scripts.replay_intervals tokens` with NumPy to repeat every token interval from the public item statistics.','',
                '## When the top choice changes','',
                '![1.7B prediction changes and three token measures](figures/prediction-changes-1.7B.svg)','',
                '![135M prediction changes and three token measures](figures/prediction-changes-135M.svg)','',
                'The [counts](results/prediction-changes.csv) separate missed predictions, recovered errors and disagreements '
                'that leave both models wrong. The [subset table](results/prediction-subsets.csv) also gives the three '
                'metrics by source, teacher confidence, entropy, token position and teacher correctness.','']
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--through',choices=PHASES,default='complete')
    args=p.parse_args()
    text=page(args.through)
    if args.verify:require(OUT.read_text()==text,'page differs')
    else:OUT.write_text(text)
    print(OUT,args.through)
