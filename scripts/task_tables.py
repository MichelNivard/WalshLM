"""Independent arithmetic and table export for the complete LightEval panels. Standard library only."""
import math,sys
from collections import Counter,defaultdict
from scripts.quality_tables import KEYS,MANDATORY,DATA,ident,table,read,require,close,digest,bounds,reference_strips

def mean(a):
    x=list(a)
    return math.fsum(x)/len(x)

def reduce(task,raw,expected):
    rows=raw['items']
    n=len(rows)
    require(n==expected['prompts']==len({r['id'] for r in rows})>0,'item coverage')
    require(sum(r['input_tokens'] for r in rows)==expected['input_tokens'],'prompt tokens')
    require(sum(r['dropped'] for r in rows)==expected['truncated_input_tokens'],'truncated tokens')
    require(sum(r['budget'] for r in rows)==expected['max_generated_tokens_sum'],'output budgets')
    shots=Counter(str(len(r['shots'])) for r in rows)
    require(shots=={k[6:]:v for k,v in expected.items() if k.startswith('shots_')},'shots')
    summary=dict(n=n,input_truncations=sum(r['dropped']>0 for r in rows),shot_counts=dict(shots))
    if 'finish' in rows[0]:
        require(all(0<=r['tokens']<=r['budget'] and r['finish'] in ('stop','eos','limit')
                    and r['truncated']==(r['finish']=='limit') for r in rows),'termination')
        summary.update(tokens=sum(r['tokens'] for r in rows),termination=dict(Counter(r['finish'] for r in rows)),
            invalid=sum(r.get('invalid',0) for r in rows),empty=sum(r['empty'] for r in rows))
    else:
        require(sum(r['choices'] for r in rows)==expected['choices'] and
                all(0<=r['choice']<r['choices'] for r in rows),'choice count')
        summary.update(tied=sum(r['tied'] for r in rows),dropped_pairs=sum(r['dropped_pairs'] for r in rows))
        require(summary['dropped_pairs']==expected['truncated_pairs'],'continuations')
    if task!='ifeval':
        require(all(r['correct'] in (0,1) for r in rows),'scores')
        return dict(summary,score=mean(r['correct'] for r in rows))
    acc={}
    by=defaultdict(dict)
    for version in ('strict','loose'):
        prompt='prompt_level_'+version+'_acc'
        inst='inst_level_'+version+'_acc'
        families=defaultdict(list)
        for r in rows:
            require(r['families'] and all(v in (0,1) for v in r[inst]) and
                    r[prompt]==int(all(r[inst])),'compliance disagreement')
            for k,v in zip(r['families'],r[inst],strict=True):families[k].append(v)
        acc[prompt]=mean(r[prompt] for r in rows)
        acc[inst]=mean(v for r in rows for v in r[inst])
        for k,values in families.items():by[k].update(n=len(values),**{version:mean(values)})
    return dict(summary,score=mean(acc.values()),families=dict(by),metrics=acc)

def gather(key,board,freeze):
    tasks=read(DATA/'task-preflight.json')['tasks']['-Instruct' if key.endswith('Instruct') else 'Base']
    doc=read(DATA/'intervals'/key/'core.json')
    spec=doc['spec']
    require(spec['key']==key and spec['freeze']==freeze and spec['draws']==20000,'interval setup')
    require(spec['code']==digest('evaluation/interval_run.py') and spec['bootstrap']==digest('evaluation/bootstrap.py'),
            'different interval implementation')
    names=MANDATORY+sorted(set(board['methods'])-set(MANDATORY))
    require(set(names)==set(board['methods']),'methods')
    controls={n for n in names if n.startswith('matched') or n in ('bf16','original','strongest')}
    require(set(spec['controls'])==controls,'controls')
    def item(p):
        require(digest(p)==spec['inputs'][str(p)],'interval provenance')
        return read(p)
    common={}
    absolute={}
    rows=[]
    families=[]
    coverage=[]
    for label in names:
        root=DATA/'core'/key/label
        d=item(root/'all.json')
        s=d['spec']
        require(s['method']==label and s['freeze']==freeze and s['key']==key,'selection')
        require(set(tasks)==set(d['tasks']),'suite')
        grouped=defaultdict(list)
        absolute[label]={}
        for task,expected in tasks.items():
            raw=item(root/(task.replace(':','-')+'.json'))
            require(raw['spec']==ident(s),'input hash')
            meta=ident(dict(stops=raw['stops'],items=[[r[k] for k in ('id','index','input_tokens','dropped','shots','budget')]
                  for r in raw['items']]))
            require(common.setdefault(task,meta)==meta,'changed request order')
            totals=reduce(task,raw,expected)
            require(totals==raw['summary']==d['tasks'][task],'task arithmetic')
            grouped[task.split(':')[0]].append(totals['score'])
            scores=dict(score=totals['score'],**totals.get('metrics',{}))
            for metric,value in scores.items():
                absolute[label]['task',task,metric]=value
            for family,v in sorted(totals.get('families',{}).items()):
                families.append(dict(checkpoint=key,method=label,family=family,instructions=v['n'],
                    strict_pct=100*v['strict'],loose_pct=100*v['loose']))
            finish=totals.get('termination',{})
            coverage.append(dict(checkpoint=key,method=label,task=task,items=totals['n'],
                shots=' '.join(k+'x'+str(v) for k,v in sorted(totals['shot_counts'].items())),
                prompt_tokens=expected['input_tokens'],input_truncations=totals['input_truncations'],
                dropped_pairs=totals.get('dropped_pairs',''),choice_ties=totals.get('tied',''),
                emitted_tokens=totals.get('tokens',''),eos=finish.get('eos',0),stop=finish.get('stop',0),
                length_limit=finish.get('limit',0),empty=totals.get('empty',''),invalid=totals.get('invalid',''),
                input_sha256=expected['sha256']))
        scores={g:mean(v) for g,v in grouped.items()}
        require(scores==d['group_scores'],'aggregate')
        scores['mean']=mean(scores.values())
        close(scores['mean'],d['mean'])
        for name,value in scores.items():absolute[label]['group',name,'score']=value
    for label,totals in absolute.items():
        for (scope,name,metric),value in totals.items():
            reports=doc['report']
            stats=(reports['tasks'][name] if scope=='task' else reports['aggregate'])[label]
            col=metric if scope=='task' else name
            require(set(stats['comparisons'])==controls-{label},'pair coverage')
            q=bounds(stats['absolute'],col,value)
            head=dict(checkpoint=key,scope=scope,task=name,metric=metric,method=label)
            rows.append(dict(**head,reference='',unit='percent',value=value*100,lo=q[col+'_lo']*100,hi=q[col+'_hi']*100))
            for ref in sorted(stats['comparisons']):
                v=100*(value-absolute[ref][scope,name,metric])
                col2=col+'_pp'
                z=bounds(stats['comparisons'][ref],col2,v)
                rows.append(dict(**head,reference=ref,unit='percentage points',value=v,lo=z[col2+'_lo'],hi=z[col2+'_hi']))
    return rows,families,coverage

def run(verify):
    f=read('configs/locked.json')
    all_rows=[[],[],[]]
    for key in KEYS:
        for out,rows in zip(all_rows,gather(key,f['boards'][key],ident(f)),strict=True):out.extend(rows)
    reference_strips([r for part in all_rows for r in part],f)
    for name,rows in zip(('task-scores','ifeval-families','task-coverage'),all_rows,strict=True):table(name,rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
