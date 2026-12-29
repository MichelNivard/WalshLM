"""Independent arithmetic for generation, swapped-order verdicts and rewrite review. No prompts needed."""
from collections import Counter,defaultdict
import math,sys
from scripts.quality_tables import KEYS,MANDATORY,DATA,ident,table,read,require,close,digest,bounds,reference_strips

COMMON=['ended','empty','truncated']
BEHAVIOR=['exact','exact_ended','role_leak','valid_json','duplicate_4gram_fraction']

def index(rows):
    return [(x['id'],x['category'],x['turn']) for x in rows]

def reduce(name,rows,count):
    seen=index(rows)
    require(len(set(seen))==len(rows)==count*(2 if name=='mt' else 1),'sample coverage')
    require(len({x[0] for x in seen})==count,'conversation count')
    if name=='mt':
        require({(i,c) for i,c,t in seen if t==1}=={(i,c) for i,c,t in seen if t==2} and
                all(t in (1,2) for _,_,t in seen),'incomplete history')
    else:require(all(t==1 for _,_,t in seen),'unexpected turn')
    groups=defaultdict(list)
    for x in rows:
        require(x['ended']+x['truncated']==1 and x['tokens']>=0 and x['prompt_tokens']>0,'termination')
        for k in COMMON:require(x[k] in (0,1),'flag')
        groups['all'].append(x)
        groups['category/'+x['category']].append(x)
        if name=='behavior':
            require(x['exact_ended']==x['exact']*x['ended'],'success at stop')
            require(all(x[k] in (0,1) for k in ('exact','role_leak')) and
                    x['valid_json'] in (None,True,False) and 0<=x['duplicate_4gram_fraction']<=1,'behavior')
            groups['history/'+x['history']].append(x)
            groups[x['history']+'/'+x['category']].append(x)
        elif name=='rewrite':
            require(0<=x['overlap']<=min(x['prediction'],x['reference']),'LCS')
            close(x['f1'],2*x['overlap']/max(1,x['prediction']+x['reference']))
        else:groups['turn/'+str(x['turn'])].append(x)
    out={}
    for k,g in groups.items():
        stats=dict(n=len(g))
        extra={'behavior':BEHAVIOR,'rewrite':['f1'],'mt':[]}[name]
        for field in ['tokens',*COMMON,*extra]:
            a=[r[field] for r in g if r[field] is not None]
            if a:stats[field]=math.fsum(a)/len(a)
        if name=='rewrite':
            stats['micro_rouge_l']=2*sum(x['overlap'] for x in g)/max(1,sum(x['prediction']+x['reference'] for x in g))
        out[k]=stats
    return out,groups

def votes(rows,expected,refs):
    require(set(index(rows))==set(expected) and len(rows)==len(expected),'MT panel')
    groups=defaultdict(list)
    for x in rows:
        require(x['reference']==(x['category'] in refs),'reference policy')
        a,b=x['votes']
        require(all(v in (None,0,1,-1) for v in (a,b)),'verdict')
        if a is None or b is None:res=('invalid',None,None)
        else:
            c=-b
            result='tie' if a!=c or a==0 else ('win' if a>0 else 'loss')
            res=(result,int(a!=c),int(a==b and a!=0))
        require(res==(x['outcome'],x['disagree'],x['reversal']),'vote reconciliation')
        t='turn-'+str(x['turn'])
        for group in ('all',x['category'],t,t+'/'+x['category']):groups[group].append(x)
    out={}
    for k,g in groups.items():
        c=Counter(x['outcome'] for x in g)
        valid=len(g)-c['invalid']
        out[k]=dict(n=len(g),valid=valid,win=c['win'],loss=c['loss'],tie=c['tie'],invalid=c['invalid'],
            win_equivalent=(2*c['win']+c['tie'])/(2*valid) if valid else None,
            reversals=sum(x['reversal'] or 0 for x in g),disagreement=sum(x['disagree'] or 0 for x in g),
            truncated=sum(sum(x['truncated']) for x in g),invalid_verdicts=sum(x['votes'].count(None) for x in g))
    return out

def estimate(raw,k,v,scale):
    if v is None:
        require(raw[k]==dict(estimate=None,ci95=None,valid_draws=0),'missing denominator')
        return dict(value=None,lo=None,hi=None,valid_draws=0)
    z=bounds(raw,k,v)
    return dict(value=scale*v,lo=scale*z[k+'_lo'],hi=scale*z[k+'_hi'],valid_draws=z[k+'_valid'])

def intervals(key,tag,freeze,controls):
    d=read(DATA/'intervals'/key/(tag+'.json'))
    s=d['spec']
    require(s['key']==key and s['freeze']==freeze and s['draws']==20000 and set(s['controls'])==controls,'interval settings')
    require(s['code']==digest('evaluation/interval_run.py') and s['bootstrap']==digest('evaluation/bootstrap.py'),
            'changed statistics code')
    def item(p):
        require(digest(p)==s['inputs'][str(p)],'interval provenance')
        return read(p)
    return d['report'],item

def review(key,freeze,order,audit,categories,judge):
    d=read(DATA/'review'/(key+'.json'))
    s=d['spec']
    require(s['key']==key and s['sample']==audit and len(set(audit))==32 and s['freeze']==freeze and
            s['judge']==judge and set(d['models'])==set(order),'review sample')
    require(len(d['probes'])==4,'review probes')
    passed=sum([p['actual'][name] for name in ('omission','addition')]==p['expected'] for p in d['probes'])
    rows=[]
    for label in order:
        m=d['models'][label]
        require([x['index'] for x in m['rows']]==audit,'review identity')
        for x in m['rows']:
            require(x['category']==categories[x['index']],'review category')
            require(all((type(x[k]) is bool if x['valid'] else x[k] is None) for k in ('omission','addition')),'flags')
        summary={k:sum(int(x[k] or 0) for x in m['rows']) for k in ('valid','omission','addition','truncated')}
        require(summary==m['summary'],'review arithmetic')
        rows.append(dict(checkpoint=key,method=label,n=len(audit),probes_correct_of_4=passed,**summary))
    return rows

def gather(key,board,freeze):
    meta=read(DATA/'extra-clean.json')
    config=read('configs/chat-eval.json')
    require(not meta['matches'] and meta['config']==digest('configs/chat-eval.json'),'panel integrity')
    judge=read('configs/judge.json')['revision']
    order=MANDATORY+sorted(set(board['methods'])-set(MANDATORY))
    require(set(board['methods'])==set(order),'coverage')
    controls={n for n in order if n.startswith('matched') or n in ('bf16','original','strongest')}
    groups=[]
    scores=[]
    mt=[]
    raw_ids={}
    common={}
    for seed in [None,*config['sampling']['seeds']]:
        for name in ('mt','behavior','rewrite'):
            tag=name+'-'+str(seed or 'greedy')
            doc,item=intervals(key,tag,freeze,controls)
            require(set(doc)==set(order),'methods')
            idx=meta['sampling'][name] if seed else list(range(meta[name+'_count']))
            pool={}
            for label in order:
                d=item(DATA/'chat'/key/label/(tag+'.json'))
                s=d['spec']
                require(s['key']==key and s['freeze']==freeze and s['config']==meta['config'] and
                        s['method']==label and d['name']==name and d['seed']==seed,'generation')
                a=d['items']
                if not seed:
                    if name=='mt':raw_ids[label]=d['digest']
                    common.setdefault(name,index(a))
                expected=[common[name][i+t*meta[name+'_count']] for t in range(2 if name=='mt' else 1) for i in idx]
                require(expected==index(a),'changed sample or order')
                require(all(x['tokens']<=config[name+'_tokens'] and x['prompt_tokens']+config[name+'_tokens']<=8192
                    for x in a),'token cap')
                for x in a:
                    # Only the second MT turn depends on a generated answer.
                    if x['turn']==1:
                        u=(name,x['id'])
                        fields=(x['prompt_tokens'],x.get('history'),x.get('reference'),x.get('valid_json') is None)
                        require(common.setdefault(u,fields)==fields,'changed request')
                result,parts=reduce(name,a,len(idx))
                require(result==d['summary'],'summary arithmetic')
                for group,v in sorted(result.items()):
                    groups.append(dict(checkpoint=key,method=label,panel=tag,group=group,n=v['n'],
                        json_cases=sum(x.get('valid_json') is not None for x in parts[group]),
                        **{k:v.get(k) for k in ['tokens',*COMMON,*BEHAVIOR,'f1','micro_rouge_l']}))
                if name=='mt':
                    pool[label]={'turn'+str(t)+'_'+k:result['turn/'+str(t)][k] for t in (1,2) for k in COMMON}
                else:
                    fields=BEHAVIOR if name=='behavior' else ['micro_rouge_l']
                    pool[label]={k:result['all'].get(k) for k in COMMON+fields}
            for label,totals in pool.items():
                z=doc[label]
                require(set(z['absolute'])==set(totals) and set(z['comparisons'])==controls-{label},'pair coverage')
                for metric,v in totals.items():
                    h=dict(checkpoint=key,method=label,panel=tag,metric=metric)
                    scores.append(dict(**h,reference='',unit='percent',**estimate(z['absolute'],metric,v,100)))
                    for other,rec in sorted(z['comparisons'].items()):
                        ref=pool[other][metric]
                        delta=100*(v-ref) if v is not None and ref is not None else None
                        scores.append(dict(**h,reference=other,unit='percentage points',
                                    **estimate(rec,metric+'_pp',delta,1)))
    file=DATA/'choices'/(key+'.json')
    require(digest(file)==board['decision'],'choice digest')
    decisions=read(file)['methods']
    doc,item=intervals(key,'judge',freeze,controls)
    seen=set()
    for label in ('4.5','3','2.5'):
        for other in dict.fromkeys(['bf16','original','matched',decisions[label]['match'],'strongest']):
            tag=label+'-vs-'+other
            seen.add(tag)
            d=item(DATA/'judge'/key/(tag+'.json'))
            s=d['spec']
            require(s['key']==key and s['method']==label and s['control']==other and s['freeze']==freeze and
                    s['judge']==judge and s['config']==meta['config'],'judge settings')
            require(s['answers']==[raw_ids[label],raw_ids[other]],'changed judged answers')
            stats=votes(d['items'],common['mt'],config['reference'])
            require(stats==d['summary'],'vote totals')
            for group,v in sorted(stats.items()):
                row=dict(checkpoint=key,method=label,reference=other,group=group,**v)
                for k,f in [('win_equivalent',None),('reversal_given_valid','reversals'),('disagreement_given_valid','disagreement')]:
                    x=(v[f]/v['valid'] if v['valid'] else None) if f else v[k]
                    if group in ('all','turn-1','turn-2'):
                        q=estimate(doc[tag][group.replace('-','')],k,x,1)
                    else:q=dict(value=x,lo=None,hi=None,valid_draws=None)
                    for sub,a in q.items():row[k+('_'+sub if sub!='value' else '')]=a
                mt.append(row)
    require(seen==set(doc),'judge coverage')
    return groups,scores,mt,review(key,freeze,order,meta['audit_sample'],[x[1] for x in common['rewrite']],judge)

def run(verify):
    f=read('configs/locked.json')
    buckets={k:[] for k in ['chat-groups','chat-contrasts','mt-local-judge','rewrite-audit']}
    for key in KEYS:
        if key.endswith('Instruct'):
            for out,rows in zip(buckets.values(),gather(key,f['boards'][key],ident(f)),strict=True):out.extend(rows)
    reference_strips([x for b in buckets.values() for x in b],f)
    for k,rows in buckets.items():table(k,rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
