"""Generate the task page from complete audited suites, including partial-campaign snapshots."""
from pathlib import Path
import argparse
from scripts.suite_audit import run
from scripts.quality_tables import read,require,DATA
from scripts.scoreboard import order
from scripts.audit_lock import LOCK,RATES

OUT=Path('TASKS.md')
HEAD={'hellaswag':'HellaSwag','piqa':'PIQA','arc':'ARC mean','arc:easy':'ARC Easy',
      'arc:challenge':'ARC Challenge','mmlu_pro':'MMLU-Pro','trivia_qa':'TriviaQA',
      'winogrande':'Winogrande','openbook_qa':'OpenBookQA','commonsense_qa':'CommonsenseQA',
      'gsm8k':'GSM8K','ifeval':'IFEval mean','bbh':'BBH mean'}
def table(fields,rows):
    def row(r):
        require(len(r)==len(fields),'width')
        return '| '+' | '.join(r)+' |'
    return [row(fields),row(['---']+['---:']*(len(fields)-1)),*[row(r) for r in rows],'']

def labels(key):
    entries=read(LOCK)['boards'][key]['methods']
    d=read(DATA/'choices'/(key+'.json'))
    names={}
    codes={}
    for tag in order(d):
        if tag in ('bf16','original'):
            names[tag]={'original':'Original NVFP4','bf16':'BF16'}[tag]
        elif tag.startswith('matched'):
            codes[tag]=chr(ord('A')+len(codes))
            names[tag]='NVFP4 '+codes[tag]+(' ★' if entries['strongest']==entries[tag] else '')
        elif tag=='strongest':
            if not any(entries[k]==entries[tag] for k in codes):names[tag]='NVFP4 ★'
        else:names[tag]=tag.removeprefix('nll-')+(' NLL' if tag.startswith('nll-') else ' bits')
    return names,{k:codes[v['match']] for k,v in d['methods'].items() if v['match']}

def fmt(value):return f'{100*value:.2f}'

def board(key,suites):
    chat=key.endswith('Instruct')
    title=key.removeprefix('SmolLM2-').replace('-Instruct',' Instruct')+('' if chat else ' Base')
    tests=read(DATA/'task-preflight.json')['tasks']['-Instruct' if chat else 'Base']
    names,match=labels(key)
    active=[k for k in names if k in suites]
    require('bf16' in active,'BF16 reference')
    count,={d['items'] for d in suites.values()}
    lines=['## '+title,'',f'{count:,} prompts per method. [Per-item statistics](results/core/{key}) · '
           f'[Selection](results/choices/{key}.json) · [Token measures](BENCHMARKS.md)','']
    rows=[]
    for tag in names:
        if tag not in suites:
            if tag=='original':rows.append([names[tag],'—','pending','—','—','—'])
            continue
        r=suites[tag]
        q=r['quality']
        rows.append([f'[{names[tag]}](results/core/{key}/{tag}/all.json)',match.get(tag,'—'),
            '**'+fmt(r['mean'])+'**',f"{q['perplexity']:.4f}",f"{q['agreement_pct']:.2f}",f"{q['accuracy_pct']:.2f}"])
    lines+=table(['Method','Fit','Core mean %','PPL','Agree %','Correct %'],rows)
    if chat:items=['ifeval','hellaswag','arc','arc:easy','arc:challenge','piqa','mmlu_pro','bbh','gsm8k']
    else:items=['hellaswag','arc','arc:easy','arc:challenge','piqa','mmlu_pro','commonsense_qa','trivia_qa',
                'winogrande','openbook_qa','gsm8k']
    extra=[k for k in active if 'nll' in k]
    main=[k for k in names if 'nll' not in k and (k in active or k=='original')]
    groups=[main]
    if extra:groups.append(['bf16','original',*[r for r in RATES if r in active],*extra])
    for j,methods in enumerate(groups):
        lines+=['### '+('Alternatives chosen by assistant loss' if j else 'Scores by task'),'']
        values=[]
        def scores(fn):return [fmt(fn(suites[t])) if t in suites else '—' for t in methods]
        for k in items:
            n=sum(v['prompts'] for name,v in tests.items() if k==name or name.startswith(k+':'))
            require(n>0,'item coverage')
            values.append([HEAD[k],f'{n:,}',*scores(lambda a:a['tasks'][k]['score'] if ':' in k else a['groups'][k])])
            if k=='ifeval':
                for level in ('prompt','inst'):
                    for mode in ('strict','loose'):
                        metric=level+'_level_'+mode+'_acc'
                        desc=('Prompt' if level=='prompt' else 'Instruction')+', '+mode
                        values.append([desc,'',*scores(lambda a:a['tasks']['ifeval']['metrics'][metric])])
        lines+=table(['Task %','Prompts',*[names[k] for k in methods]],values)
    return lines

def page(partial):
    panels=run(partial)
    lines=['# SmolLM2 task benchmarks','']
    if partial:
        lines+=['**In progress.** Each entry covers a complete suite. Missing results are pending. '
                'Only checkpoints with a complete BF16 reference are shown.','']
    lines+=['All results are local measurements on the frozen weights decoded to BF16. The core mean gives equal '
            'weight to the nine Base or seven Instruct task groups. ARC averages Easy and Challenge. BBH averages '
            'its 27 subtasks. IFEval averages strict and loose scores at prompt and instruction level. '
            'Component scores appear separately and do not enter the mean a second time.','',
            'GSM8K uses five examples and BBH uses three. Other tasks are zero-shot. '
            'IFEval, GSM8K, BBH and TriviaQA score model-generated answers. The other tasks score candidate '
            'continuations with the pinned character normalization. [Evaluation protocol](PROTOCOL.md) · '
            '[Prompt hashes](results/task-preflight.json) · [Independent prompt checks](results/prompt-check.json)','',
            'Fit letters refer to NVFP4 controls within a checkpoint. ★ marks the NVFP4 selection on development data. '
            'Duplicate artifacts appear once. PPL, BF16 agreement and next-token accuracy use the separate '
            'common-prefix evaluation. Task percentages are specific to their scoring rules.','']
    for k in ('SmolLM2-1.7B','SmolLM2-1.7B-Instruct','SmolLM2-135M','SmolLM2-135M-Instruct'):
        if 'bf16' in panels[k]:lines+=board(k,panels[k])
    if not partial:
        lines+=['See the [paired task intervals](results/task-scores.csv), [generation and coverage counts](results/task-coverage.csv) '
                'and [IFEval constraint families](results/ifeval-families.csv).','']
    lines+=['## Reproduce the page','',
            'Run the following command using Python 3.12 from the repository root. '
            'It checks the item counts, allowed fields, alignment, task arithmetic, group means and duplicate labels.','',
            '~~~bash','python3 -m scripts.suite_page --verify'+(' --partial' if partial else ''),'~~~','']
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    text=page(a.partial)
    if a.verify:require(text==OUT.read_text(),'task page')
    else:OUT.write_text(text)
    print(OUT)

