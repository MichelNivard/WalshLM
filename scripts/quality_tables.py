"""Recompute locked token metrics from public item statistics. Standard library only."""
import csv,hashlib,io,json,math,sys
from collections import defaultdict
from pathlib import Path
from scripts.audit_public import close,require,metrics,read,digest

def ident(obj):
    raw=json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()

DATA=Path('results')
MANDATORY=['bf16','original','matched','4.5','3','2.5','strongest']
KEYS=['SmolLM2-'+s+v for s in ('135M','1.7B') for v in ('','-Instruct')]

def check_record(d,teacher,chat):
    groups=defaultdict(list)
    ids=set()
    sampled=high=0
    kl=[]
    for i,(r,t) in enumerate(zip(d['items'],teacher['items'],strict=True)):
        require(i==r['index']==t['index'],'item numbering')
        require(all(r[k]==t[k] for k in ('domain','source','length','origin')),'item identity')
        require(r['origin'] not in ids,'duplicate origin')
        ids.add(r['origin'])
        u,v=r['metrics'],t['metrics']
        require(u.keys()==v.keys(),'metric coverage')
        for k,x in u.items():
            n,ll,agree,correct=x
            require(0<=n<=r['length']-1 and v[k][0]==n==v[k][2] and ll>=0 and math.isfinite(ll)
                    and all(float(j).is_integer() and 0<=j<=n for j in (n,agree,correct)),'invalid count')
            require(agree+abs(correct-v[k][3])<=n,'impossible concordance')
            if n:groups[k].append(x)
        n=u['primary'][0]
        require(u['full'][0]==r['length']-1 and n>0,'window')
        if not chat:require(u['primary']==u['full'],'plain targets')
        require(u['teacher_right'][0]==v['primary'][3],'teacher-correct mask')
        require(u['teacher_right'][2]==u['teacher_right'][3],'matched correct')
        require(u['teacher_wrong'][2]+u['teacher_wrong'][3]<=u['teacher_wrong'][0],'matched errors')
        for part in ('teacher_','positions_','margin_','entropy_'):
            tab=[x for f,x in u.items() if f.startswith(part)]
            require(bool(tab),'missing partition')
            for j,total in enumerate(u['primary']):close(total,math.fsum(x[j] for x in tab))
        groups['domain/'+r['domain']].append(u['primary'])
        groups['source/'+r['source']].append(u['primary'])
        if r['domain'] in ('c4','github'):groups['context/'+str(r['length'])].append(u['primary'])
        diag=r['diagnostics']
        sampled+=diag['sampled']
        kl.append(diag['kl_sum'])
        flips=sum(u[k][0]-u[k][2] for k in u if k.startswith('margin_') and float(k[7:])>.5)
        require(flips==diag['high_margin_flips'],'margin flips')
        high+=flips
    summary=d['summary']
    require(set(groups)==set(summary['metrics']),'metric coverage')
    for k,x in groups.items():metrics(summary['metrics'][k],x)
    ref=summary['metrics']['primary']
    require(sampled==summary['kl_count']==(ref['n']+127)//128 and high==summary['high_margin_flips'],'diagnostics')
    close(math.fsum(kl)/sampled,summary['kl'])
    if d['method']!='bf16':close(d['bf16']['excess_nll'],ref['nll']-teacher['summary']['metrics']['primary']['nll'])
    return summary

def bounds(record,key,value):
    q=record[key]
    close(value,q['estimate'])
    lo,hi=q['ci95']
    require(0<q['valid_draws']<=20000 and math.isfinite(lo) and math.isfinite(hi) and lo<=hi,'interval')
    return {key:value,key+'_lo':lo,key+'_hi':hi,key+'_valid':q['valid_draws']}

def compare(now,ref,pair):
    out={}
    for name,value in [('relative_perplexity_pct',100*(now['perplexity']/ref['perplexity']-1)),
                       ('excess_nll',now['nll']-ref['nll']),
                       ('accuracy_pp',now['accuracy_pct']-ref['accuracy_pct']),
                       ('agreement_pp',now['agreement_pct']-ref['agreement_pct'])]:
        out.update(bounds(pair,name,value))
    return out

def report(key,split,freeze,board,match):
    chat=key.endswith('Instruct') and split=='main'
    record=read(DATA/'intervals'/key/('tokens-'+split+'.json'))
    spec=record['spec']
    require(spec['key']==key and spec['freeze']==freeze and spec['draws']==20000,'interval setup')
    require(spec['code']==digest('evaluation/interval_run.py') and spec['bootstrap']==digest('evaluation/bootstrap.py'),
            'different interval implementation')
    names=MANDATORY+sorted(set(board['methods'])-set(MANDATORY))
    details=record['report']
    require(set(names)==set(board['methods'])==set(details['summary']),'model labels')
    controls={n for n in names if n.startswith('matched') or n in ('bf16','original','strongest')}
    require(set(spec['controls'])==controls,'reference set')
    base=DATA/'quality'/key/'decoded'/split
    teacher=read(base/'bf16.json')
    results=[]
    pairs=[]
    for name in names:
        file=base/(name+'.json')
        require(spec['inputs'][str(file)]==digest(file),'file digest')
        d=read(file)
        method=board['methods'][name]
        require(d['method']==name and d['spec']==teacher['spec'] and d['spec']['freeze']==freeze
                and d['spec']['split']==split and d['spec']['checkpoint']==key and d['backend']=='decoded','wrong input')
        field='model.safetensors' if name=='bf16' else 'packed.safetensors'
        require(d['artifact']==method['hashes'][field],'model digest')
        summary=check_record(d,teacher,chat)
        require(summary==details['summary'][name],'interval summary')
        for part,p in details['estimates'].items():
            subset={'pooled':'primary'}.get(part,part.replace('domain-','domain/').replace('length-','context/'))
            vals=summary['metrics'][subset]
            require(p['targets']==vals['n'] and set(p['results'])==set(names),'target count')
            if split=='main' and subset=='primary':require(vals['n']>=(250000 if chat else 1000000),'token quota')
            z=p['results'][name]
            common=dict(checkpoint=key,split=split,subset=subset,method=name,matched=match.get(name,''))
            row=dict(**common,items=p['items'],targets=vals['n'],artifact=d['artifact'],projection_bytes=method['projection_bytes'],
                     correct=vals['correct'],matches=vals['matches'],agreement_pct=vals['agreement_pct'],accuracy_pct=vals['accuracy_pct'],
                     excess_nll_over_bf16=vals['nll']-teacher['summary']['metrics'][subset]['nll'])
            for k,v in [('nll',vals['nll']),('perplexity',vals['perplexity']),
                        ('accuracy',vals['accuracy_pct']/100),('agreement',vals['agreement_pct']/100)]:
                row.update(bounds(z['absolute'],k,v))
            for k in ('kl','kl_count','high_margin_flips'):row[k]=summary[k] if part=='pooled' else ''
            results.append(row)
            require(set(z['comparisons'])==controls-{name},'reference contrasts')
            for ref,x in z['comparisons'].items():
                other=details['summary'][ref]['metrics'][subset]
                pairs.append(dict(**common,reference=ref,**compare(vals,other,x)))
    return results,pairs

def table(name,rows,verify):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest=DATA/(name+'.csv')
    data=f.getvalue().encode()
    if verify or dest.exists():require(dest.read_bytes()==data,'table changed '+name)
    else:
        tmp=dest.with_suffix('.partial')
        tmp.write_bytes(data)
        tmp.replace(dest)
    print(name,len(rows),'rows',digest(dest))

def reference_strips(rows,locked):
    """Attach the verified candidate and original NVFP4 primary metrics to every task row."""
    cache={}
    freeze=ident(locked)
    def strip(key,method):
        if key not in cache:
            panel=locked['boards'][key]
            summary=report(key,'main',freeze,panel,{})[0]
            cache[key]={x['method']:{k:x[k] for k in ('perplexity','agreement_pct','accuracy_pct')}
                for x in summary if x['subset']=='primary'}
        return cache[key][method]
    for x in rows:
        key=x['checkpoint']
        for field,prefix in [('method',''),('reference','ref_'),(None,'original_')]:
            label=x.get(field) if field else 'original'
            if field and field not in x:continue
            for k,v in strip(key,label or 'original').items():
                x[prefix+k]=v if label else ''
    return rows

def run(verify):
    d=read('configs/locked.json')
    freeze=ident(d)
    overall=[]
    paired=[]
    for key in KEYS:
        b=d['boards'][key]
        f=DATA/'choices'/(key+'.json')
        require(digest(f)==b['decision'],'choice digest')
        ctrl={k:v['match'] for k,v in read(f)['methods'].items() if v['match']}
        for split in ['main','prose' if key.endswith('Instruct') else 'continuity']:
            rows,pairs=report(key,split,freeze,b,ctrl)
            overall.extend(rows)
            paired.extend(pairs)
    main=[r for r in overall if r['split']=='main' and r['subset']=='primary']
    require(sum(r['method'] in MANDATORY[:6] for r in main)==24,'primary panel')
    for k,rows in [('quality-main',main),('quality-breakdown',overall),('quality-comparisons',paired)]:
        table(k,rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
