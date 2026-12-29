"""Rebuild shortlists, speed ties and selected recipes from public development files only."""
from pathlib import Path
import sys,statistics
from scripts.audit_public import arithmetic,cost
from scripts.quality_tables import read,digest,require,ident,table,KEYS
from scripts.candidates import signature,rate,counterpart
from scripts.stability import shortlist,decision,RATES
D=Path('results')

def inputs(key,registry):
    source=read(D/('source-'+key+'.json'))
    invalid=read(D/'superseded.json')
    limits=dict(zip(RATES,source['budget_bytes'],strict=True),nv=source['budget_bytes'][0])
    data={}
    for rid,row in sorted(registry.items()):
        c=row['config']
        if c['key']!=key:continue
        require(row['superseded']==(rid in invalid),'superseded flag')
        if rid in invalid:continue
        f=D/'dev'/'fitted'/key/(rid+'.json')
        require(row['eval_sha256']==digest(f) and c['revision']==source['revision'],'input checksum')
        d=read(f)
        require(d['method']==rid and d['key']==key and d['artifact']==row['artifact_sha256'],'fit identity')
        arithmetic(d)
        sig=signature(c)
        sid=ident(sig)
        seed=c['seed']
        b=cost(source,sig['mode'])
        entry=data.setdefault(sid,dict(method=sig,rate=rate(sig),bytes=b,eligible=b<=limits[rate(sig)],
            runs={},scores={}))
        if seed in entry['runs']:
            old=entry['scores'][seed]
            require(old['artifact']==d['artifact'] and old['total']==d['total'],'duplicate fit differs')
            continue
        entry['runs'][seed]=rid
        entry['scores'][seed]=d
    return data

def timings(key,panel):
    report=read(D/'timing'/('development-'+key+'.json'))
    require(report['scope']=='development' and report['key']==key,'timing scope')
    out={}
    for x in report['rows']:
        s=x['label']
        require(s not in out and (x['runtime'],x['backend'],x['batch'],x['length'],x['topology'],x['natural'])
            ==('torch','triton',1,512,'single',False),'common workload')
        q=x['summary']
        out[s]=dict(run=panel['release_runs'][s],artifact=x['artifact'],median_ms=q['step_ms']['median'],
            repeats=q['repeats'],timing=x['id'],decode_tps=q['decode_tps'])
    require(set(out)==set(panel['release_runs']),'timing coverage')
    return out

def replay(key,registry,check=True):
    entries=inputs(key,registry)
    panel=shortlist(key,entries)
    if not check:return panel
    recorded=read(D/'choices'/(key+'.json'))
    require(recorded['panel']==ident(panel),'changed shortlist')
    out=decision(key,entries,panel,timings(key,panel))
    require(out==recorded,'selection differed '+key)
    for r in RATES:
        f=out['methods'][r]
        sig=f['signature']
        require(not sig['prose'],'prose winner')
        require(counterpart(sig)==out['methods'][f['match']]['signature'],'control mismatch')
    print(key,len(entries),'recipes,',len(panel['treatments']),'repeated, identical choices',flush=True)
    return out

def summary(key,out):
    base=read(D/'dev'/'initial'/key/'nv.json')
    for s,e in sorted(out['replicates'].items()):
        rates=e['rate']
        sig=e['signature']
        board=out['selection'][rates]
        if key.endswith('Instruct') and rates!='nv' and not sig['prose']:board=board['dialogue']
        labels=[k for k,v in out['methods'].items() if v['signature_id']==s]
        trials=[e['trials'][str(seed)] for seed in out['seeds']]
        row=dict(checkpoint=key,rate=rates,mode=sig['mode'],signature=s,role=' '.join(sorted(labels)),
            leader=board['primary_leader']==s,nll_leader=board['nll_leader']==s,frontier=s in board['frontier'],
            within_se=s in board['within_se'],A=sig['A'],B=sig['B'],mix=sig['mix'],prose=sig['prose'],
            weighting=sig['weighting'],keep=sig['keep'],variant=sig['variant'],draws=len(trials),seed1729=trials[0]['run'],
            step_ms=e['latency']['median_ms'],primary_mean=e['summary']['primary']['mean'],
            primary_sd=e['summary']['primary']['sd'])
        row['selection_pool']='all' if rates=='nv' or not key.endswith('Instruct') or sig['prose'] else 'dialogue'
        for metric in ('perplexity','agreement_pct','accuracy_pct'):
            vals=[t['total'][metric] for t in trials]
            row[metric]=statistics.mean(vals)
            row[metric+'_sd']=statistics.stdev(vals)
            row['matched_'+metric]=statistics.mean(t['matched_total'][metric] for t in trials)
            row['original_'+metric]=base['total'][metric]
        yield row

def run(keys,preview,verify):
    registry=read(D/'registry.json')
    rows=[]
    for key in keys:
        require(key in KEYS,'unknown checkpoint')
        out=replay(key,registry,not preview)
        if preview:print(key,ident(out),len(out['treatments']))
        else:rows.extend(summary(key,out))
    if not preview and list(keys)==list(KEYS):table('calibration-repeats',rows,verify)

if __name__=='__main__':
    run([k for k in sys.argv[1:] if not k.startswith('--')] or KEYS,'--preview' in sys.argv,'--verify' in sys.argv)

