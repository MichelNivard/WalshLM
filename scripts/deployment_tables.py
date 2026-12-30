"""Replay the numerical and generation diagnostics for the deployed, batch-one subset."""
from collections import Counter
import math,sys
from scripts.quality_tables import KEYS,DATA,ident,table,read,require,close,digest,check_record
from scripts.suite_audit import COMMON,restricted,LOCK,sha256
from scripts.storage_audit import FORMATS
from scripts import chat_tables,task_tables

EDGES=[.05,.1,.25,.5,1.]
CHAT={'mt','rewrite','behavior'}

def verify_drift(p,n,parts=None):
    counts,flips=p['counts'],p['changes']
    require(len(counts)==len(flips)==6 and sum(counts)==n==p['n']>0 and
            sum(flips)==p['flips'] and sum(flips[4:])==p['above_half'],'drift coverage')
    require(all(type(a) is type(b) is int and 0<=b<=a for a,b in zip(counts,flips)),'drift counts')
    require(0<=p['error2']<math.inf and 0<p['norm2']<math.inf,'logit energy')
    rms=math.sqrt(p['error2']/p['norm2'])
    close(p['relative_rms'],rms)
    require(p['flag']==(rms>.02 or p['above_half']>0),'drift threshold')
    m=p['largest']
    if sum(flips):
        k=max(i for i,v in enumerate(flips) if v)
        require(0<=m<math.inf and ([-1]+EDGES)[k]<m<=(EDGES+[math.inf])[k],'largest flip')
    else:require(m==0,'no flips')
    if parts is not None:
        for field in ('counts','changes'):
            require(p[field]==list(map(sum,zip(*(r[field] for r in parts),strict=True))),'margin pool')
        require(m==max(r['largest'] for r in parts),'max margin')
        for field in ('norm2','error2'):close(p[field],math.fsum(r[field] for r in parts))

def verify_cache(d):
    probe=d['cache_probe']
    require(probe['tokens']==96 and probe['index']==next(i for i,r in enumerate(d['items']) if r['length']>96),
            'cache fixture')
    verify_drift(probe['incremental'],4)
    verify_drift(probe['last_only'],1)
    if 'reference' not in d['spec']:
        require(d['drift'] is None and all('drift' not in r for r in d['items']),'unexpected drift')
        return
    parts=[]
    for r in d['items']:
        verify_drift(r['drift'],r['length']-1)
        parts.append(r['drift'])
    full=d['summary']['metrics']['full']
    verify_drift(d['drift'],full['n'],parts)
    if d['spec']['reference']['runtime']=='torch':
        require(d['drift']['flips']==full['n']-full['matches'],'BF16 reference mismatch')

def check_task(name,record,ids,reference):
    rows=record['items']
    n=len(ids)
    require(all(sha256(r['reply']) and sha256(r['prompt']) for r in rows),'missing response or prefix digest')
    if name in CHAT:
        require([r['id'] for r in rows if r['turn']==1]==ids,'chat order')
        stats,_=chat_tables.reduce(name,rows,n)
        require(stats==record['summary'],'chat counts')
        return
    require([r['id'] for r in rows]==ids,'core order')
    for r in rows:
        restricted(name,{k:v for k,v in r.items() if k not in ('prompt','reply')})
        require(all(r[k]==reference[r['id']][k] for k in COMMON),'core inputs')
    selected=[reference[i] for i in ids]
    expected=dict(prompts=n,input_tokens=sum(r['input_tokens'] for r in selected),
        truncated_input_tokens=sum(r['dropped'] for r in selected),max_generated_tokens_sum=sum(r['budget'] for r in selected))
    expected.update(Counter('shots_'+str(len(r['shots'])) for r in selected))
    require(task_tables.reduce(name,record,expected)==record['summary'],'core counts')

def paired(now,before):
    require(len(now)==len(before)>0,'response coverage')
    a=b=0
    for r,s in zip(now,before,strict=True):
        require((r['id'],r.get('turn'))==(s['id'],s.get('turn')),'changed reply order')
        same=r['prompt']==s['prompt']
        if r.get('turn')!=2:require(same,'changed prompt')
        a+=same
        b+=r['reply']==s['reply']
    return a,b

def roster(sizes):
    seen=set()
    expected={}
    for tag in sorted(sizes):
        s=sizes[tag]['safetensors']
        if s is None:
            require(tag in FORMATS,'missing packed input')
            expected['ggml',tag]='conventional'
            continue
        if s['sha256'] in seen:continue
        seen.add(s['sha256'])
        plain=tag=='bf16'
        expected['torch',tag]='bf16' if plain else 'triton'
        expected['ggml',tag]='bf16' if plain else 'hip'
        if not plain:expected['decoded',tag]='decoded'
    return expected

def task_sources(key,generated):
    chat=key.endswith('Instruct')
    if chat:
        tests=read(DATA/'task-preflight.json')['tasks']['-Instruct']
        names={'ifeval','gsm8k',*CHAT,*(n for n in tests if n.startswith('bbh:'))}
    else:names={'gsm8k','trivia_qa'}
    require(generated.keys()==names,'generation tasks')
    reference={}
    for name in sorted(names):
        n={'behavior':10,'mt':8,'rewrite':6}.get(name,1 if name.startswith('bbh:') else 8)
        require(len(set(generated[name]))==len(generated[name])==n,'sample sizes')
        if name not in CHAT:
            raw=read(DATA/'core'/key/'bf16'/(name.replace(':','-')+'.json'))
            reference[name]={r['id']:r for r in raw['items'] if r['id'] in generated[name]}
            require(len(reference[name])==n,'unknown test id')
    return reference

def verify_case(key,runtime,tag,backend,d,sizes,teacher):
    spec=d['spec']
    s,c=spec['shared'],spec['case']
    ggml=runtime=='ggml'
    size=sizes[tag]['gguf' if ggml else 'safetensors']
    require(s==teacher['spec']['shared'] and (c['runtime'],c['label'],c['backend'])==(runtime,tag,backend)
        and c['key']==key and c['manifest']==s['freeze'] and c['split']=='deployment'
        and c['artifact']==size['sha256'],'case input')
    require(c['attention']==('ggml' if ggml else 'sdpa-aotriton-enabled'),'attention')
    if c['backend']=='triton':require(c['version']==3,'dispatch')
    if ggml:
        buffers=d['offload']['buffers']
        require(bool(d['offload']['placement']),'placement')
        if backend=='hip':
            depth=30 if '135M' in key else 24
            require(len(buffers)==1 and sum(buffers.values())==depth*7 and not any('CPU' in k for k in buffers),
                    'unexpected packed offload')
        else:require(not buffers,'unexpected custom type')
    else:require(not d['offload'],'unexpected offload')
    target=None
    if backend in ('triton','hip') or (ggml and tag=='bf16'):
        target=dict(runtime='torch' if tag=='bf16' else 'decoded',artifact=sizes[tag]['safetensors']['sha256'])
    require(spec.get('reference')==target,'decoded source')
    master=(runtime,tag)==('torch','bf16')
    check_record(dict(d,method='bf16' if master else 'candidate'),teacher,key.endswith('Instruct'))
    verify_cache(d)
    return size

def quality(d,prefix=''):
    q=d['summary']['metrics']['primary']
    return {prefix+k:q[k] for k in ('n','nll','perplexity','matches','agreement_pct','correct','accuracy_pct')}

def panel(key,freeze):
    folder=DATA/'deployed'/key
    sizes=read(DATA/'storage'/'deployment'/(key+'.json'))['rows']
    expected=roster(sizes)
    require({(p.parent.name,p.stem) for p in folder.glob('*/*.json')}==set(expected),'deployment roster')
    records={(r,t):read(folder/r/(t+'.json')) for r,t in expected}
    teacher=records['torch','bf16']
    s=teacher['spec']['shared']
    require(s['freeze']==freeze and s['key']==key and s['margin_upper']==EDGES and s['batch']==1 and
            s['prefill_tokens']==512 and s['seed']==104729,'deployment settings')
    require(all(digest(f)==h for f,h in s['code'].items()),'deployment code')
    source=task_sources(key,s['generated'])
    out=[]
    generations=[]
    for (rt,tag),backend in expected.items():
        d=records[rt,tag]
        size=verify_case(key,rt,tag,backend,d,sizes,teacher)
        original=records[rt,'original']
        target=d['spec'].get('reference')
        aligned=records[target['runtime'],tag] if target else None
        info=dict(checkpoint=key,runtime=rt,backend=backend,method=tag,file_bytes=size['file_bytes'],
            projection_bpw=size['projection_bpw'],**quality(d),**quality(original,'original_'))
        p=d['drift']
        kv=d['cache_probe']['incremental']
        last=d['cache_probe']['last_only']
        result=dict(info,excess_nll=info['nll']-teacher['summary']['metrics']['primary']['nll'],
            reference=target['runtime'] if target else None,kv_relative_rms=kv['relative_rms'],kv_flips=kv['flips'],
            kv_flag=kv['flag'],last_relative_rms=last['relative_rms'],last_flips=last['flips'],last_flag=last['flag'])
        for col in ('n','flips','above_half','largest','relative_rms','flag'):
            result['drift_'+col]=p[col] if p else None
        out.append(result)
        require(d['generation'].keys()==s['generated'].keys(),'generated coverage')
        for name,ids in s['generated'].items():
            gen=d['generation'][name]
            check_task(name,gen,ids,source.get(name))
            rows=gen['items']
            base=teacher['generation'][name]['items']
            prompts,replies=paired(rows,base)
            paired_prompts=paired_replies=None
            if aligned:paired_prompts,paired_replies=paired(rows,aligned['generation'][name]['items'])
            record=dict(info,task=name,turns=len(rows),tokens=sum(x['tokens'] for x in rows),
                empty=sum(x['empty'] for x in rows),at_cap=sum(x['truncated'] for x in rows),
                same_prompts_bf16=prompts,same_replies_bf16=replies,same_prompts_reference=paired_prompts,
                same_replies_reference=paired_replies)
            def metrics(g):
                r=g['summary']
                if name=='mt':return {'eos_fraction':r['all']['ended']}
                if name=='behavior':return {k:r['all'][k] for k in ('exact','exact_ended','role_leak')}
                if name=='rewrite':return {'micro_rouge_l':r['all']['micro_rouge_l']}
                return dict(score=r['score'],**r.get('metrics',{}))
            for metric,score in metrics(gen).items():
                generations.append(dict(record,metric=metric,value=score,
                    original=metrics(original['generation'][name])[metric],bf16=metrics(teacher['generation'][name])[metric],
                    reference=metrics(aligned['generation'][name])[metric] if aligned else None))
    return out,generations

def run(verify):
    freeze=ident(read(LOCK))
    main,gen=[],[]
    for key in KEYS:
        quality_rows,reply_rows=panel(key,freeze)
        main.extend(quality_rows)
        gen.extend(reply_rows)
    table('deployment-quality',main,verify)
    table('deployment-generation',gen,verify)

if __name__=='__main__':run('--verify' in sys.argv)

