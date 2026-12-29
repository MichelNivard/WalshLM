"""Independent arithmetic and referential-integrity checks from a public clone. Standard library only."""
import csv,math,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter

def require(test,what):
    if not test:raise ValueError(what)

def close(x,y):
    if not math.isclose(float(x),float(y),abs_tol=1.e-10,rel_tol=1.e-11):raise ValueError((x,y))

def read(path):return json.loads(Path(path).read_bytes())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(totals,stats):
    n,nll,agree,correct=map(math.fsum,zip(*stats,strict=True))
    require(n>0 and n==int(n) and agree==int(agree) and correct==int(correct)
        and 0<=agree<=n and 0<=correct<=n and nll>=0,'counts')
    for k,x in dict(n=n,nll=nll/n,perplexity=math.exp(nll/n),matches=agree,
            correct=correct,accuracy_pct=100*correct/n,agreement_pct=100*agree/n).items():close(totals[k],x)
    return nll/n

def arithmetic(result):
    by=defaultdict(list)
    for r in result['items']:
        n,nll,a,b=r['stats']
        require(n>=0 and 0<=a<=n and 0<=b<=n and nll>=0 and all(float(x).is_integer() for x in (n,a,b)),'item')
        by[r['source']].append(r['stats'])
    require(set(result['domains'])==set(by),'domain coverage')
    means=[metrics(result['domains'][k],s) for k,s in by.items()]
    metrics(result['total'],[r['stats'] for r in result['items']])
    if result['key'].endswith('Instruct'):
        families=defaultdict(dict)
        for g in result['generation']:
            f=families[g['family']]
            require(g['index'] not in f and g['success'] in (0,1),'repeated or invalid response')
            f[g['index']]=g['success']
        require(set(families)=={'constraints','memory','rewrite'},'chat panel')
        means=[]
        for k,f in families.items():
            require(set(f)==set(range(32)),'response indexes')
            means.append(sum(f.values())/len(f))
            close(result['generated_scores'][k],means[-1])
    else:require(len(by)==3 and not result['generation'],'Base panel')
    close(result['primary'],math.fsum(means)/len(means))
    return sorted((r['id'],r['source'],r['stats'][0]) for r in result['items'])

def cost(source,mode):
    n=source['weights']
    require(n==32*source['groups'] and source['projections']==7*source['layers'],'shape counts')
    if mode=='bf16':return n*2
    if mode=='seedlm':return n//2
    width=dict(nv=18,w4=18,pair=12,w2=10,d4=10,d4x=10)[mode.split('-')[0]]
    return width*(n//32)+4*source['projections']

def development():
    registry=read('results/registry.json')
    invalid=read('results/superseded.json')
    seen=set()
    samples={}
    names=defaultdict(set)
    counts=Counter()
    common=Counter()
    jobs=Counter()
    for row in csv.DictReader(Path('results/development.csv').open()):
        key=row['checkpoint']
        src=read('results/source-'+key+'.json')
        root=Path('results/dev')
        name=row['method']
        names[key].add(name)
        rid=row['run_id']
        if rid=='initial':
            code={'BF16':'bf16','original NVFP4':'nv','paper SeedLM':'seedlm'}.get(name,name.split()[0])
            d=read(root/'initial'/key/(code+'.json'))
            require(d['method']==code,'initial row')
        else:
            require(rid not in seen,'duplicate run')
            seen.add(rid)
            path=root/'fitted'/key/(rid+'.json')
            item=registry[rid]
            require(item['eval_sha256']==digest(path),'evaluation digest '+rid)
            d=read(path)
            cfg=item['config']
            code=cfg['mode']
            require(name==('matched NVFP4' if code=='nv' else code),'mode')
            require(d['method']==rid and item['layers']==src['layers'] and cfg['revision']==src['revision'],'identity')
            require(item['artifact_sha256']==d['artifact'] and cfg['key']==key,'weight identity')
            require(item['superseded']==(rid in invalid)==bool(int(row['superseded'])),'superseded flag')
            for k in ('A','B','seed'):close(row[k],cfg[k])
            close(row['norm_mix'],cfg['mix'])
            if rid not in invalid:
                counts[key]+=1
                jobs[(key,row['stage'])]+=1
        require(d['split']=='development' and d['key']==key and d['artifact']==row['artifact_sha256'],'source')
        require(int(row['projection_bytes'])==cost(src,code),'charged bytes')
        sample=arithmetic(d)
        require(sample==samples.setdefault(key,sample) and len({x[0] for x in sample})==len(sample),'unpaired panel')
        if code=='bf16':close(d['total']['agreement_pct'],100)
        t=d['total']
        for field,column in [('n','n'),('perplexity','perplexity'),('agreement_pct','BF16_agreement_pct'),
                              ('accuracy_pct','next_token_accuracy_pct')]:close(t[field],row[column])
        close(row['selection_score'],d['primary'])
        for family,v in d['generated_scores'].items():close(row[family],v)
        common[key]+=int(t['n'])
    require(seen==set(registry) and set(invalid)<=seen,'registry coverage')
    require(set(names)=={'SmolLM2-'+s+c for s in ('135M','1.7B') for c in ('','-Instruct')},'checkpoints')
    for key in sorted(names):
        require(names[key]>={'BF16','original NVFP4','matched NVFP4'},'reference coverage')
        if '135M' in key:require(jobs[key,'cross']+jobs[key,'recheck']==64,'valid calibration cross')
        print(key,counts[key],'active fits,',len(samples[key]),'paired items,',common[key],'positions across all rows')
    print(len(registry),'fit records checked including',len(invalid),'superseded')
    return seen

if __name__=='__main__':development()
