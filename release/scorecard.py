"""Report the task scores of a frozen release alongside its exact common-prefix comparators."""
from pathlib import Path
import csv,math,json,subprocess
from scripts.quality_tables import ident

def pinned(rev,path):
    f=Path(path)
    blob=subprocess.check_output(['git','show',rev+':'+f.as_posix()])
    if blob!=f.read_bytes():raise ValueError('benchmark revision mismatch '+str(f))
    if f.suffix=='.csv':return list(csv.DictReader(blob.decode().splitlines()))
    return json.loads(blob)

def panel(key,rate,revision,quality,repo):
    def get(path):return pinned(revision,path)
    chat=key.endswith('Instruct')
    lock=get('configs/locked.json')
    freeze=ident(lock)
    methods=lock['boards'][key]['methods']
    match=get('results/choices/'+key+'.json')['methods'][rate]['match']
    labels=[('BF16','bf16'),('Original NVFP4','original'),('Matched NVFP4',match),
            ('Strongest NVFP4','strongest'),('WalshLM',rate)]
    core=get('results/task-scores.csv')
    def score(data,tag):
        s=data['spec']
        if s['freeze']!=freeze or s['key']!=key or s['method']!=tag:raise ValueError('task manifest')
        return data
    names=(['IFEval strict','GSM8K','Rewrite','Exact + stop'] if chat else
            ['HellaSwag','ARC Easy','ARC Challenge','TriviaQA','GSM8K'])
    header=['Method','Core mean',*names,'PPL','Agree %','Correct %']
    table=['| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)]
    for name,tag in labels:
        q=quality[name]
        obj=get(f'results/quality/{key}/decoded/main/{tag}.json')
        artifact=methods[tag]['hashes']['model.safetensors' if tag=='bf16' else 'packed.safetensors']
        if (obj['summary']['metrics']['primary']!=q or obj['artifact']!=artifact or
            obj['spec']['freeze']!=freeze or obj['method']!=tag):raise ValueError('token results')
        d=score(get(f'results/core/{key}/{tag}/all.json'),tag)
        row,=[r for r in core if r['checkpoint']==key and r['method']==tag and r['scope']=='group'
              and r['task']=='mean' and r['metric']=='score' and not r['reference']]
        if not math.isclose(100*d['mean'],float(row['value'])):raise ValueError('core mean')
        t=d['tasks']
        if chat:
            def generation(test,metric):
                g=score(get(f'results/chat/{key}/{tag}/{test}-greedy.json'),tag)
                if g['seed'] is not None or g['name']!=test:raise ValueError('expected greedy generation')
                return g['summary']['all'][metric]
            values=[t['ifeval']['metrics']['prompt_level_strict_acc'],t['gsm8k']['score'],
                    generation('rewrite','micro_rouge_l'),generation('behavior','exact_ended')]
        else:
            values=[t[k]['score'] for k in ('hellaswag','arc:easy','arc:challenge','trivia_qa','gsm8k')]
        scores=[d['mean'],*values]
        if len(values)!=len(names) or not all(0<=v<=1 for v in scores):raise ValueError('task score')
        row=[name,*[f'{100*v:.2f}' for v in scores],f"{q['perplexity']:.4f}",
             f"{q['agreement_pct']:.2f}",f"{q['accuracy_pct']:.2f}"]
        table.append('| '+' | '.join(row)+' |')
    doc=get('results/intervals/'+key+'/tokens-main.json')
    if doc['spec']['freeze']!=freeze or doc['spec']['draws']!=20000:raise ValueError('token interval')
    comparisons=doc['report']['estimates']['pooled']['results'][rate]['comparisons']
    def effect(name,tag):
        z=comparisons[tag]['accuracy_pp']
        delta=quality['WalshLM']['accuracy_pct']-quality[name]['accuracy_pct']
        if not math.isclose(delta,z['estimate'],abs_tol=1.e-10) or z['valid_draws']!=20000:
            raise ValueError('accuracy contrast')
        lo,hi=z['ci95']
        return f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}] against {name}"
    contrasts=', '.join(effect(*j) for j in labels[:3])
    detail=('IFEval strict counts prompts that meet every instruction under strict scoring. The core mean uses the average of all four IFEval metrics. Rewrite is micro ROUGE-L on OpenRewrite-Eval. Exact + stop requires a correct response and a turn terminator on the custom chat tests. The last two tests are outside the core mean.'
            if chat else 'ARC Easy and Challenge contribute their average to the core mean. TriviaQA and GSM8K use generated answers.')
    population='conversations' if chat else 'documents'
    return ('The next-token accuracy differences in percentage points were '+contrasts+'. The brackets give 95% paired intervals from 20,000 resamples of '+population+'.\n\n'
            '### Task scores\n\n'
            'The core mean averages the task groups in the [pinned SmolLM2 evaluation]('+repo+'/blob/'+revision+'/PROTOCOL.md). The table shows selected tasks and repeats the three token metrics for context. All scores except perplexity (PPL) are percentages. '+detail+'\n\n'
            +'\n'.join(table)+'\n\n[All task results and paired intervals]('+repo+'/blob/'+revision+'/results/task-scores.csv)\n\n')

