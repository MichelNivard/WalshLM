"""Reconstruct the controlled transfer comparison from the public development records."""
from pathlib import Path
import sys
from scripts.candidates import counterpart,signature,rate
from scripts.range_report import contrasts
from scripts.quality_tables import KEYS,table,require,metrics,close
from walshlm.queue import atomic,read,sha,ident
from walshlm.ranking import responses,effect

D=Path('results')
RATES=('4.5','3','2.5')

def records(key,registry):
    index={}
    for rid,e in sorted(registry.items()):
        c=e['config']
        if c['key']!=key or e['superseded']:continue
        s=ident(signature(c)),c['seed']
        if s in index:
            require(registry[index[s]]['artifact_sha256']==e['artifact_sha256'],'duplicate treatment')
        index.setdefault(s,rid)
    def score(sig,seed=1729):
        rid=index[ident(sig),seed]
        e=registry[rid]
        p=D/'dev'/'fitted'/key/(rid+'.json')
        require(sha(p)==e['eval_sha256'],'development checksum')
        d=read(p)
        require(d['key']==key and d['method']==rid and d['artifact']==e['artifact_sha256'],'model identity')
        metrics(d['total'],[r['stats'] for r in d['items']])
        _,v=responses(d)
        if key.endswith('Instruct'):
            for family,values in zip(sorted(d['generated_scores']),v,strict=True):
                close(d['generated_scores'][family],values.mean())
        return d
    return score

def row(key,r,label,d,sig,original):
    z=dict(checkpoint=key,rate=r,role=label,run=d['method'],artifact=d['artifact'],signature=ident(sig) if sig else '',
        layout=sig['mode'] if sig else label,A=sig['A'] if sig else '',B=sig['B'] if sig else '',
        weighting=sig['weighting'] if sig else '',prose=sig['prose'] if sig else '',seed=1729 if sig else '')
    for prefix,v in [('',d),('original_',original)]:
        for k in ('n','perplexity','agreement_pct','accuracy_pct'):z[prefix+k]=v['total'][k]
        z[prefix+'macro']=v['primary']
        for k in ('constraints','memory','rewrite'):z[prefix+k]=v['generated_scores'][k]
    return z

def panel(base,registry):
    key=base+'-Instruct'
    require(key in KEYS,'checkpoint')
    b,c=[read(D/'choices'/(k+'.json')) for k in (base,key)]
    for k,a in [(base,b),(key,c)]:
        require(a['checkpoint']==k and a['release_seed']==1729 and a['split']=='development','decision')
    bs=records(base,registry)
    cs=records(key,registry)
    original,bf16=[read(D/'dev'/'initial'/key/(k+'.json')) for k in ('nv','bf16')]
    rows=[]
    report={}
    for r in RATES:
        tr=b['methods'][r]['signature']
        native=c['methods'][r]['signature']
        nll=c['replicates'][c['selection'][r]['nll_leader']]['signature']
        require(not tr['prose'] and not native['prose'] and tr['weighting']=='uniform','calibration')
        require(all(rate(x)==r for x in (native,nll,tr)),'rate')
        runs={}
        specs={}
        for label,sig in [('transferred',tr),('chat',native),('nll',nll)]:
            for tag,config in [(label,sig),('matched_'+label,counterpart(sig))]:
                d=cs(config)
                if label=='transferred':
                    require(d['artifact']!=bs(config)['artifact'],'Base and Instruct share bytes')
                if label=='chat':
                    member=r if tag==label else c['methods'][r]['match']
                    require(c['methods'][member]['runs']['1729']==d['method'],'changed selection')
                specs[tag]=config
                runs[tag]=d
        runs.update(original=original,bf16=bf16)
        for label,d in runs.items():rows.append(row(key,r,label,d,specs.get(label),original))
        def compare(x,y):
            if runs[x]['method']==runs[y]['method']:return dict(identical=True)
            return contrasts(runs[x],runs[y])
        comparisons={label:compare('chat',label) for label in runs if label!='chat'}
        for label in ('transferred','nll'):
            comparisons[label+'_vs_matched']=compare(label,'matched_'+label)
            comparisons['interaction_'+label]=effect([(1,runs['chat']),(-1,runs[label]),
                (-1,runs['matched_chat']),(1,runs['matched_'+label])])
        report[r]=dict(signatures=specs,artifacts={k:x['artifact'] for k,x in runs.items()},
            runs={k:x['method'] for k,x in runs.items()},contrasts=comparisons)
    return rows,dict(key=key,base=ident(b),instruct=ident(c),rates=report)

def run(verify):
    registry=read(D/'registry.json')
    rows=[]
    effects={}
    for base in KEYS:
        if base.endswith('Instruct'):continue
        more,effects[base]=panel(base,registry)
        rows+=more
    data=dict(development=True,seed=1729,draws=20000,
        contrast='Chat winner minus reference on Instruct. Interaction subtracts the matching NVFP4 contrast.',
        panels=effects)
    out=D/'transfer.json'
    if verify:require(read(out)==data,'transfer comparisons')
    else:atomic(out,data)
    require(len(rows)==48,'transfer rows')
    table('transfer',rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)
