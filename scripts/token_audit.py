"""Audit finished decoded rows against the public lock, split counts and teacher with no ML libraries."""
from collections import Counter
import argparse
from scripts.audit_lock import LOCK,sha256
from scripts.quality_tables import check_record,KEYS,MANDATORY,DATA,ident,read,digest,require

def description(key,split):
    if split=='continuity':
        require(not key.endswith('Instruct'),'continuity scope')
        return dict(wiki2=(298,304978,304680,dict(wiki2=298)))
    if split=='prose':
        require(key.endswith('Instruct'),'prose scope')
        key=key.removesuffix('-Instruct')
    else:require(split=='main','unknown split')
    f=read(DATA/('split-'+key+'.json'))
    out={}
    for part in f['splits']:
        if not part['set'].startswith('test-'):continue
        name=part['set'].removeprefix('test-').removesuffix('-104729')
        if key.endswith('Instruct'):
            out[name]=(part['examples'],part['input_tokens'],part['assistant_tokens'],part['sources'])
        else:
            out[name]=(part['docs'],part['tokens'],part['targets'],part['counts'])
    require(len(out)==2,'missing split')
    return out

def membership(items,description):
    require(set(description)=={x['domain'] for x in items},'domains')
    for item in items:
        require(set(item)=={'origin','index','source','domain','metrics','length','diagnostics'},'item fields')
        require(sha256(item['origin']),'origin key')
        require(set(item['diagnostics'])=={'sampled','kl_sum','high_margin_flips'},'diagnostics')
    for domain,expected in description.items():
        subset=[x for x in items if x['domain']==domain]
        obs=(len(subset),sum(x['length'] for x in subset),sum(x['metrics']['primary'][0] for x in subset),
             Counter(x['source'] for x in subset))
        require(obs==expected,'unexpected counts for '+domain)

def inspect(key,split,lock,partial=False):
    board=lock['boards'][key]
    root=DATA/'quality'/key/'decoded'/split
    names=MANDATORY+sorted(set(board['methods'])-set(MANDATORY))
    allowed={root/(k+'.json') for k in names}
    present=set(root.glob('*.json'))
    require(present<=allowed and (partial or present==allowed),'label coverage')
    if not present:return {},None
    teacher=read(root/'bf16.json')
    spec=teacher['spec']
    require(spec['checkpoint']==key and spec['freeze']==ident(lock) and spec['split']==split,'panel')
    require(sha256(spec['input']) and all(sha256(v) for v in spec['code'].values()),'input digests')
    shape=description(key,split)
    seen={}
    out={}
    for name in names:
        path=root/(name+'.json')
        if path not in present:continue
        row=read(path)
        require(row['method']==name and row['spec']==spec and row['backend']=='decoded','wrong comparison')
        entry=board['methods'][name]
        expect=entry['hashes']['model.safetensors' if name=='bf16' else 'packed.safetensors']
        require(row['artifact']==expect,'changed weights')
        fingerprint=ident({k:v for k,v in row.items() if k!='method'})
        require(fingerprint==seen.setdefault(expect,fingerprint),'one artifact has multiple scores')
        membership(row['items'],shape)
        summary=check_record(row,teacher,key.endswith('Instruct') and split=='main')
        q=summary['metrics']['primary']
        out[name]=dict(total=q,sha256=digest(path))
    return out,spec['input']

def run(partial=False):
    lock=read(LOCK)
    seen={}
    count=0
    pairs=0
    for key in KEYS:
        for split in ('main','prose' if key.endswith('Instruct') else 'continuity'):
            stats,stamp=inspect(key,split,lock,partial)
            if not stats:continue
            kind=(key.removesuffix('-Instruct'),'main') if split=='prose' else (key,split)
            require(seen.setdefault(kind,stamp)==stamp,'different prose histories')
            for name,data in stats.items():
                q=data['total']
                count+=1
                pairs+=int(split=='main' and name in MANDATORY[:6])
                print(f"{key} {split} {name} {q['n']} targets, PPL {q['perplexity']:.5f}, "
                      f"agreement {q['agreement_pct']:.3f}%, accuracy {q['accuracy_pct']:.3f}%")
    if not partial:require(pairs==24,'missing primary comparisons')
    print(count,'rows verified including',pairs,'of 24 required primary rows')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true',help='allow missing files in an unfinished comparison')
    run(p.parse_args().partial)
