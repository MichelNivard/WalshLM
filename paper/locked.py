"""Print the locked comparisons from checked interval reports, with no development scores."""
import math
from scripts.quality_tables import ident,digest,require,close
from scripts.scoreboard import order
from .typeset import read,result

RATES=('4.5','3','2.5')
BASE='SmolLM2-'
KEYS=[BASE+s+tag for s in ('1.7B','135M') for tag in ('','-Instruct')]

def label(key):
    return key.removeprefix(BASE).replace('-Instruct',' Instruct')+('' if key.endswith('Instruct') else ' Base')

class Board:
    def __init__(self,key):
        self.key=key
        self.chat=key.endswith('Instruct')
        self.name=label(key)
        lock=read('configs/locked.json')
        self.freeze=ident(lock)
        frozen=lock['boards'][key]
        self.methods=frozen['methods']
        file='results/choices/'+key+'.json'
        require(frozen['decision']==digest(file),'decision')
        d=read(file)
        self.match={k:v['match'] for k,v in d['methods'].items() if v['match']}
        self.reports={}
        self.files=result('storage/deployment/'+key)
        require(self.files['freeze']==self.freeze,'storage')
        self.names={'bf16':'BF16','original':'Original NVFP4'}
        self.codes={}
        self.all=[]
        self.main=[]
        for tag in order(d):
            entry=self.methods[tag]
            if tag=='strongest' and any(self.methods[k]==entry for k in self.codes):continue
            if tag.startswith('matched'):
                self.codes[tag]=chr(ord('A')+len(self.codes))
                self.names[tag]='NVFP4 '+self.codes[tag]+(' *' if entry==self.methods['strongest'] else '')
            elif tag=='strongest':self.names[tag]='NVFP4 selected *'
            elif tag in self.match:self.names[tag]=entry['mode']+(' (NLL)' if tag.startswith('nll-') else '')
            self.all.append(tag)
            if 'nll' not in tag:self.main.append(tag)
        require({'bf16','original',*RATES,*[self.match[r] for r in RATES]}<=set(self.main),'incomplete references')
        self.n=self.tok('bf16')['n']
        for tag in self.all:
            t=self.tok(tag)
            require(t['n']==self.n,'target count')
            close(t['accuracy_pct'],100*t['correct']/self.n)
            close(t['agreement_pct'],100*t['matches']/self.n)
            close(t['perplexity'],math.exp(t['nll']))
            e=self.methods[tag]
            f=self.file(tag)
            require(f['sha256']==e['hashes']['model.safetensors' if tag=='bf16' else 'packed.safetensors'],'artifact')
            require(f['projection_bytes']==e['projection_bytes'],'payload')
    def file(self,tag):return self.files['rows'][tag]['safetensors']
    def report(self,split='main'):
        if split not in self.reports:
            d=result('intervals/'+self.key+'/tokens-'+split)
            spec=d['spec']
            require(spec['freeze']==self.freeze and spec['key']==self.key and spec['draws']==20000,'interval setup')
            require(spec['bootstrap']==digest('evaluation/bootstrap.py') and spec['code']==digest('evaluation/interval_run.py'),'code')
            for path,h in spec['inputs'].items():require(digest(path)==h,'changed test receipt')
            self.reports[split]=d['report']
        return self.reports[split]
    def tok(self,tag,subset='primary',split='main'):
        return self.report(split)['summary'][tag]['metrics'][subset]
    def effects(self,tag,ref,part='pooled',split='main'):
        r=self.report(split)['estimates'][part]['results'][tag]['comparisons'][ref]
        name={'pooled':'primary'}.get(part,part.replace('domain-','domain/').replace('length-','context/'))
        a,z=[self.tok(v,name,split) for v in (tag,ref)]
        close(r['relative_perplexity_pct']['estimate'],100*(a['perplexity']/z['perplexity']-1))
        for k in ('agreement','accuracy'):close(r[k+'_pp']['estimate'],a[k+'_pct']-z[k+'_pct'])
        return r
    def compact(self,tag):
        if tag in RATES:return tag+' bits'
        return self.names[tag]
    def quality(self,tag,subset='primary',split='main',places=3):
        q=self.tok(tag,subset,split)
        return [f"{q['perplexity']:.{places}f}",f"{q['agreement_pct']:.2f}",f"{q['accuracy_pct']:.2f}"]

def interval(row,digits=2):
    lo,hi=row['ci95']
    require(row['valid_draws']==20000 and lo<=hi,'interval coverage')
    return f"{row['estimate']:+.{digits}f}  [{lo:+.{digits}f}, {hi:+.{digits}f}]".replace('-','−')

def reference(b,p):
    q=p.quality('original')
    b.note(f"{p.name}  /  Original NVFP4 on {p.n:,} targets     •     PPL {q[0]}     •     BF16 agreement {q[1]}%     •     accuracy {q[2]}%")

def tokens(b,key):
    p=Board(key)
    b.start('Locked benchmarks   /   common prefixes',p.name+' on reference histories')
    count=p.report()['estimates']['pooled']['items']
    noun='assistant tokens in' if p.chat else 'targets in'
    kind='conversations' if p.chat else 'documents'
    b.para(f"Each row predicts the same {p.n:,} {noun} {count:,} {kind}. We decode the stored projection weights once and evaluate the whole model in BF16. Agreement measures whether the top choice matches the teacher. Accuracy counts predictions that match the observed next token.")
    rows=[]
    for tag in p.main:
        f=p.file(tag)
        q=p.tok(tag)
        rows.append([p.names[tag],p.codes[p.match[tag]] if tag in p.match else '–',
            f"{f['projection_bpw']:.4f}",f"{f['file_bpw']:.3f}",*p.quality(tag,places=4),f"{q['correct']:,}"])
    b.table(['Method','Fit','Proj.','File','PPL','Agree %','Acc. %','Correct'],rows,
            [120,34,52,47,63,66,56,68],accent=[p.main.index(tag) for tag in RATES],height=18,size=9.4)
    b.note('Fit letters identify the corresponding NVFP4 treatment. The asterisk marks the NVFP4 selection on development data. Proj. includes matrix gains. File counts all Safetensors bytes per unique model parameter. Both rates are in bits.')
    b.head('Paired changes at the same prefixes')
    rows=[]
    for rate in RATES:
        match=p.match[rate]
        for ref,short in [('bf16','BF16'),('original','Original NVFP4'),(match,'NVFP4 '+p.codes[match])]:
            z=p.effects(rate,ref)
            rows.append([rate+' vs '+short,*[interval(z[k]) for k in ('relative_perplexity_pct','agreement_pp','accuracy_pp')]])
    b.table(['Projection bits','PPL change %','Agreement, pp','Accuracy, pp'],rows,
            [100,138,134,134],accent=[2,5,8],height=17.6,size=8.75)
    b.note('PPL change equals 100 × (candidate PPL / reference PPL − 1). Agreement and accuracy use candidate minus reference in percentage points. Brackets give paired 95% percentile intervals over 20,000 resamples within domain. We resample whole '+kind+' and hold the fitted weights fixed.')
    b.head('How to read the trade-off')
    r=p.effects('4.5',p.match['4.5'])
    s=p.effects('3',p.match['3'])
    a=p.effects('2.5','bf16')
    b.para(f"At the same projection rate, 4.5-bit WalshLM reduced perplexity by {-r['relative_perplexity_pct']['estimate']:.2f}% and increased accuracy by {r['accuracy_pp']['estimate']:.2f} percentage points relative to its fitted NVFP4 control. At 3 bits the accuracy change against its own 4.5-bit control was {s['accuracy_pp']['estimate']:+.2f} points. At 2.5 bits the gap from BF16 reached {-a['accuracy_pp']['estimate']:.2f} points.")
    if p.chat:b.note('Only assistant content enters these scores. The generator must also decide how to begin and end replies and how to continue from its own earlier output.')
    else:b.note('This panel pools C4 and GitHub by token count. The separately reported WikiText-2 continuity check never enters this average.')

def primary(b):
    for k in KEYS:tokens(b,k)

