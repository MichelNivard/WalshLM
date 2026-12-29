"""Build the paired estimates directly from the locked per-item reports."""
from pathlib import Path
import math,sys,os
import numpy as np
from walshlm.queue import sha,ident,read,atomic
from evaluation.freeze import gate,FROZEN,RATES
from . import bootstrap as b
from . import core_run,chat_run,tokens

DATA=Path('results')
def eq(x,y):
    if not math.isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-11):raise ValueError((x,y))

class Panel:
    def __init__(self,key):
        self.key=key
        self.chat=key.endswith('Instruct')
        self.pins={}
        self.out=DATA/'intervals'/key
        self.freeze=gate(key,'bf16')[2]
        board=read(FROZEN)['boards'][key]
        self.labels=['bf16','original','matched','strongest',*RATES]
        self.labels.extend(sorted(set(board['methods'])-set(self.labels)))
        self.ctrl=[s for s in self.labels if s in ('bf16','original','strongest') or s.startswith('matched')]
        for label in self.labels:
            entry=board['methods'][label]
            if entry['kind'] not in ('bf16','original') and not entry.get('run'):raise ValueError('missing fit')
    def file(self,p):
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        self.pins[str(p)]=sha(p)
        return read(p)
    def validate(self,spec,label):
        if spec['freeze']!=self.freeze or spec['key']!=self.key or spec['method']!=label:raise ValueError('wrong panel')
    def save(self,name,report):
        path=self.out/(name+'.json')
        spec=dict(key=self.key,inputs=self.pins,freeze=self.freeze,controls=self.ctrl,code=sha(__file__),
                  bootstrap=sha(b.__file__),draws=b.DRAWS,seed=b.SEED)
        core_run.save_result(path,dict(spec=spec,report=report))
        print('verified',path,sha(path),flush=True)
        self.pins={}
    def quality(self):
        for split in ('main','prose' if self.chat else 'continuity'):
            panel={}
            common=None
            summary={}
            for label in self.labels:
                d=self.file(DATA/'quality'/self.key/'decoded'/split/(label+'.json'))
                spec=d['spec']
                if (spec['freeze']!=self.freeze or spec['checkpoint']!=self.key or d['method']!=label
                    or spec['split']!=split or d['backend']!='decoded'):raise ValueError('wrong quality reports')
                if common is not None and spec!=common:raise ValueError('unpaired implementation')
                common=spec
                panel[label]=d['items']
                if tokens.aggregate(d['items'])!=d['summary']:raise ValueError('summary mismatch')
                summary[label]=d['summary']
            def report(sample,field='primary',suffix=''):
                return b.token_panel(sample,self.ctrl,self.key+'-'+split+'-'+field+suffix,field=field)
            estimates=dict(pooled=report(panel))
            for label,record in summary.items():
                values=estimates['pooled']['results'][label]['absolute']
                for field in ('agreement','accuracy','perplexity','nll'):
                    if field in ('accuracy','agreement'):
                        eq(100*values[field]['estimate'],record['metrics']['primary'][field+'_pct'])
                    else:eq(values[field]['estimate'],record['metrics']['primary'][field])
            if split=='main' and self.chat:
                for field in ('first','end','full'):estimates[field]=report(panel,field)
            if split!='continuity':
                for field in (['domain'] if self.chat and split=='main' else ['domain','length']):
                    for v in sorted({r[field] for r in panel['bf16']}):
                        part={k:[x for x in rows if x[field]==v] for k,rows in panel.items()}
                        tag=field+'-'+str(v)
                        estimates[tag]=report(part,suffix=tag)
            self.save('tokens-'+split,dict(summary=summary,estimates=estimates))
    def core(self):
        base=DATA/'core'/self.key
        totals={label:self.file(base/label/'all.json') for label in self.labels}
        raw={}
        for label,r in totals.items():self.validate(r['spec'],label)
        result={}
        for task in core_run.core.suite(self.chat):
            panel={}
            for label in self.labels:
                record=self.file(base/label/(task.replace(':','-')+'.json'))
                if record['spec']!=ident(totals[label]['spec']):raise ValueError('changed task pin')
                if core_run.summary(task,record['items'])!=totals[label]['tasks'][task]:raise ValueError('changed score')
                panel[label]=record['items']
            raw[task]=b.task_panel(task,panel,self.key+'-'+task)
            result[task]=b.contrasts(raw[task],self.labels,self.ctrl)
            for i,label in enumerate(self.labels):
                eq(raw[task]['score'][0,i],totals[label]['tasks'][task]['score'])
        agg=b.combine(raw)
        for i,label in enumerate(self.labels):
            eq(agg['mean'][0,i],totals[label]['mean'])
            for k,v in totals[label]['group_scores'].items():eq(agg[k][0,i],v)
        self.save('core',dict(tasks=result,aggregate=b.contrasts(agg,self.labels,self.ctrl)))
    def chat_tasks(self):
        if not self.chat:raise ValueError(self.key)
        for seed in ['greedy','1729','3253']:
            for name in ['behavior','mt','rewrite']:
                panel={}
                summaries={}
                for label in self.labels:
                    p=DATA/'chat'/self.key/label/(name+'-'+seed+'.json')
                    record=self.file(p)
                    self.validate(record['spec'],label)
                    if record['name']!=name or str(record['seed'] or 'greedy')!=seed:raise ValueError('generation settings')
                    rows=record['items']
                    summaries[label]=chat_run.summary(name,rows)
                    if summaries[label]!=record['summary']:raise ValueError('chat summary')
                    panel[label]=rows
                v=b.responses(name,panel,self.key+'-'+name+'-'+seed)
                for k,values in v.items():
                    for i,label in enumerate(self.labels):
                        if name=='mt':
                            group='turn/'+k[4]
                            metric=k.split('_',1)[1]
                        else:group,metric='all',k
                        target=summaries[label][group].get(metric)
                        if target is not None:eq(values[0,i],target)
                self.save(name+'-'+seed,b.contrasts(v,self.labels,self.ctrl))
    def judge(self):
        d=read(DATA/'choices'/(self.key+'.json'))
        reports={}
        for r in RATES:
            for label in dict.fromkeys(['bf16','original','matched',d['methods'][r]['match'],'strongest']):
                tag=r+'-vs-'+label
                x=self.file(DATA/'judge'/self.key/(tag+'.json'))
                self.validate(x['spec'],r)
                if x['spec']['control']!=label:raise ValueError('wrong comparator')
                reports[tag]=b.judge(x['items'],self.key+'-mt-judge')
                for k in ('all','turn1','turn2'):
                    ref=x['summary'][k.replace('turn','turn-')]['win_equivalent']
                    value=reports[tag][k]['win_equivalent']['estimate']
                    if ref is None and value is None:continue
                    eq(ref,value)
        self.save('judge',reports)

def run(key,*tasks):
    panel=Panel(key)
    stages=dict(quality=panel.quality,core=panel.core)
    if panel.chat:stages.update(chat=panel.chat_tasks,judge=panel.judge)
    for name in tasks or stages:stages[name]()
if __name__=='__main__':run(*sys.argv[1:])
