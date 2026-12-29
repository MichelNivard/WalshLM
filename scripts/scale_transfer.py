"""Did extra scale bits help relative to a wide selector? Paired follow-ups, no ranking."""
import sys
from scripts.transfer_report import D,records,RATES,row
from scripts.candidates import counterpart,rate
from scripts.quality_tables import require,close,table
from scripts.range_report import contrasts
from walshlm.queue import atomic,read,ident
from walshlm.ranking import responses,effect

BASE='SmolLM2-1.7B'
CHAT=BASE+'-Instruct'

def compared(a,b):
    ids,x=responses(a)
    refs,y=responses(b)
    require(ids==refs,'unpaired chat prompts')
    counts={k:int(t.sum()) for k,t in [('only_page',x>y),('only_wide',y>x),('both',(x+y)==2),('neither',(x+y)==0)]}
    require(sum(counts.values())==96,'prompt coverage')
    pair=contrasts(a,b)
    close(96*pair['primary']['gain'],counts['only_page']-counts['only_wide'])
    return dict(counts=counts,**pair)

def run(verify=False):
    base=read(D/'choices'/(BASE+'.json'))
    data=read(D/('range-changes-'+CHAT+'.json'))
    require(data['development'] and data['seed']==base['release_seed']==1729,'follow-up policy')
    get=records(CHAT,read(D/'registry.json'))
    controls={k:read(D/'dev'/'initial'/CHAT/(m+'.json')) for k,m in [('original','nv'),('bf16','bf16')]}
    result={}
    rows=[]
    for r in RATES:
        picked=base['methods'][r]['signature']
        alt,=[x['signature'] for x in data['rows'] if x['signature']['A']==4 and rate(x['signature'])==r]
        require(picked==dict(alt,mode=picked['mode']) and picked['A']==picked['B']==4,'confounded settings')
        require(counterpart(picked)==counterpart(alt),'control differs')
        names={s['mode'].split('-')[1]:s['mode'] for s in [picked,alt]}
        require(set(names)=={'page','wide'},'need different layouts')
        obs={}
        effects={}
        for n in (1,4):
            configs={k:dict(picked,mode=v,A=n,B=n) for k,v in names.items()}
            configs['matched']=counterpart(configs['page'])
            models={**controls,**{k:get(v) for k,v in configs.items()}}
            for label,model in models.items():
                rows.append(dict(multiplier=n,**row(CHAT,r,label,model,configs.get(label),controls['original'])))
            obs[n]=models
            effects[str(n)]=compared(models['page'],models['wide'])
            print(r,n,effects[str(n)]['counts'],flush=True)
        interaction=effect([(1,obs[4]['page']),(-1,obs[4]['wide']),(-1,obs[1]['page']),(1,obs[1]['wide'])])
        result[r]=dict(transfer=picked['mode'],chat_followup=alt['mode'],effects=effects,interaction=interaction,
            first_draw_runs={str(n):{k:t['method'] for k,t in v.items()} for n,v in obs.items()})
    report=dict(checkpoint=CHAT,seed=1729,split='development',base_decision=ident(base),range_followup=ident(data),
        direction='Dynamic page minus wide. Interaction subtracts the 1x difference from the 4x difference.',
        rates=result)
    dest=D/'scale-transfer.json'
    if verify or dest.exists():require(read(dest)==report,'scale transfer changed')
    else:atomic(dest,report)
    table('scale-transfer',rows,verify)

if __name__=='__main__':run('--verify' in sys.argv)

