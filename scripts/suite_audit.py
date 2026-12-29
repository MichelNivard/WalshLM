"""Audit only finished task suites. Check prompt order, allowed item fields, scores and artifact aliases."""
import argparse,re
from collections import defaultdict
from scripts.quality_tables import KEYS,DATA,ident,read,digest,require,close
from scripts.task_tables import mean,reduce
from scripts.audit_lock import LOCK,sha256

COMMON={'id','index','input_tokens','dropped','shots','budget'}
CHOICE={'choice','choices','correct','tied','dropped_pairs'}
GEN={'tokens','finish','truncated','empty'}
INSTRUCTIONS={'families',*[level+'_level_'+condition+'_acc' for level in ('inst','prompt') for condition in ('strict','loose')]}

def restricted(name,row):
    choice=name not in ('ifeval','gsm8k','trivia_qa') and not name.startswith('bbh:')
    fields=COMMON|(CHOICE if choice else GEN|(INSTRUCTIONS if name=='ifeval' else {'correct','invalid'}))
    require(fields==set(row) and sha256(row['id']),'unexpected response data')
    require(isinstance(row['shots'],list) and all(type(i) is int and i>=0 for i in row['shots']),'shot indices')
    omit={'shots','id'}
    if not choice:
        require(row['finish'] in ('eos','limit','stop'),'termination')
        omit.add('finish')
    if name=='ifeval':
        require(all(re.fullmatch('[a-z0-9_]+:[a-z0-9_]+',f) for f in row['families']),'constraint names')
        omit.add('families')
        for col in ('inst_level_strict_acc','inst_level_loose_acc'):
            require(len(row[col])==len(row['families']) and all(v in (0,1) for v in row[col]),'constraints')
            omit.add(col)
    require(all(type(row[k]) in (int,bool) and row[k]>=0 for k in fields-omit),'numeric fields')

def panel(key,partial,study,expected):
    root=DATA/'core'/key
    labels=study['boards'][key]['methods']
    available={p.parent.name for p in root.glob('*/all.json')}
    require(available<=set(labels) and (partial or available==set(labels)),'method coverage')
    chat=key.endswith('Instruct')
    order={}
    settings={}
    artifacts={}
    out={}
    for tag in sorted(available):
        folder=root/tag
        report=read(folder/'all.json')
        s=report['spec']
        require(s['freeze']==ident(study) and s['method']==tag and s['key']==key,'changed task source')
        require(set(expected)==set(report['tasks']),'suite')
        require({f.name for f in folder.glob('*.json')}=={'all.json',*[k.replace(':','-')+'.json' for k in expected]},'file list')
        local={k:v for k,v in s.items() if k!='method'}
        require(local==settings.setdefault('code',local),'different implementation')
        require(all(digest(f)==h for f,h in s['code'].items()),'source version')
        scores=defaultdict(list)
        count=0
        for test,meta in expected.items():
            f=folder/(test.replace(':','-')+'.json')
            raw=read(f)
            require(set(raw)=={'spec','items','stops','summary'} and raw['spec']==ident(s),'wrong task result')
            stops=['Question:','Question'] if not chat and test in ('gsm8k','trivia_qa') else []
            require(raw['stops']==stops,'stop strings')
            for item in raw['items']:restricted(test,item)
            require(sorted(r['index'] for r in raw['items'])==list(range(meta['prompts'])),'coverage')
            common=ident([[r[k] for k in sorted(COMMON)] for r in raw['items']])
            require(order.setdefault(test,common)==common,'changed prompts')
            fingerprint=(ident(labels[tag]),test)
            values=ident(raw['items'])
            require(artifacts.setdefault(fingerprint,values)==values,'alias mismatch')
            totals=reduce(test,raw,meta)
            require(totals==raw['summary']==report['tasks'][test],'arithmetic')
            scores[test.split(':')[0]].append(totals['score'])
            count+=totals['n']
        groups={k:mean(v) for k,v in scores.items()}
        require(groups==report['group_scores'],'group scores')
        close(report['mean'],mean(groups.values()))
        q=read(DATA/'quality'/key/'decoded'/'main'/(tag+'.json'))
        require(q['spec']['freeze']==s['freeze'] and q['method']==tag,'quality references')
        out[tag]=dict(items=count,groups=groups,tasks=report['tasks'],mean=report['mean'],quality=q['summary']['metrics']['primary'])
    return out

def run(partial=False):
    lock=read(LOCK)
    preflight=read(DATA/'task-preflight.json')['tasks']
    data={}
    for key in KEYS:
        d=panel(key,partial,lock,preflight['-Instruct' if key.endswith('Instruct') else 'Base'])
        data[key]=d
        for tag,r in d.items():
            x=r['quality']
            print(f"{key} {tag} {r['items']:,} items, mean {100*r['mean']:.3f}%, "
                  f"PPL {x['perplexity']:.4f}, agree {x['agreement_pct']:.2f}%, accuracy {x['accuracy_pct']:.2f}%")
    print(sum(map(len,data.values())),'complete suites verified')
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)

