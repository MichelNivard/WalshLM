"""Replay paired draws from public statistics using NumPy. No checkpoints, raw text or accelerator."""
import argparse,math
from scripts.quality_tables import read,digest,require,ident,DATA,KEYS
from evaluation import bootstrap as b

def equal(actual,expected,path=()):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),('keys',path))
        for k,r in expected.items():equal(actual[k],r,(*path,k))
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),('size',path))
        for i,r in enumerate(expected):equal(actual[i],r,(*path,i))
    elif isinstance(expected,float):
        require(type(actual) in (float,int) and math.isclose(actual,expected,rel_tol=1.e-10,abs_tol=1.e-10),('estimate',path))
    else:require(actual==expected,('value',path))

class Public:
    def __init__(self,key):
        study=read('configs/locked.json')
        self.key=key
        self.lock=ident(study)
        self.chat=key.endswith('Instruct')
        self.methods=study['boards'][key]['methods']
        self.names=['bf16','original','matched','strongest','4.5','3','2.5']
        self.names+=sorted(set(self.methods)-set(self.names))
        self.controls=[k for k in self.names if k in ('bf16','original','strongest') or k.startswith('matched')]
    def report(self,tag):
        d=read(DATA/'intervals'/self.key/(tag+'.json'))
        s=d['spec']
        require(s['key']==self.key and s['freeze']==self.lock and s['controls']==self.controls,'inputs')
        require(s['draws']==b.DRAWS==20000 and s['seed']==b.SEED==20261229,'sampling')
        require(digest(b.__file__)==s['bootstrap'] and s['code']==digest('evaluation/interval_run.py'),'code')
        self.remaining=dict(s['inputs'])
        return d['report']
    def fetch(self,path):
        require(self.remaining.pop(str(path))==digest(path),'changed observations')
        return read(path)
    def finish(self,tag):
        require(not self.remaining,'unused observations')
        print(self.key,tag,b.DRAWS,'draws verified',flush=True)
    def tokens(self):
        for split in ['main','prose' if self.chat else 'continuity']:
            tag='tokens-'+split
            expected=self.report(tag)
            records={n:self.fetch(DATA/'quality'/self.key/'decoded'/split/(n+'.json')) for n in self.names}
            panel={n:r['items'] for n,r in records.items()}
            tests={'pooled':('primary','',panel)}
            if split=='main' and self.chat:
                for k in ('first','end','full'):tests[k]=(k,'',panel)
            if split!='continuity':
                for field in (['domain'] if self.chat and split=='main' else ['domain','length']):
                    for v in sorted({r[field] for r in panel['bf16']}):
                        part=field+'-'+str(v)
                        subset={n:[x for x in rows if x[field]==v] for n,rows in panel.items()}
                        tests[part]=('primary',part,subset)
            actual={}
            for name,(field,suffix,rows) in tests.items():
                actual[name]=b.token_panel(rows,self.controls,self.key+'-'+split+'-'+field+suffix,field=field)
            equal(dict(estimates=actual,summary={n:r['summary'] for n,r in records.items()}),expected)
            self.finish(tag)
    def core(self):
        expected=self.report('core')
        root=DATA/'core'/self.key
        totals={n:self.fetch(root/n/'all.json') for n in self.names}
        tasks=read('results/task-preflight.json')['tasks']['-Instruct' if self.chat else 'Base']
        require(all(set(v['tasks'])==set(tasks) for v in totals.values()),'tasks')
        raw={}
        for task in tasks:
            name=task.replace(':','-')+'.json'
            panel={n:self.fetch(root/n/name)['items'] for n in self.names}
            raw[task]=b.task_panel(task,panel,self.key+'-'+task)
        actual={k:b.contrasts(x,self.names,self.controls) for k,x in raw.items()}
        aggregate=b.contrasts(b.combine(raw),self.names,self.controls)
        equal(dict(tasks=actual,aggregate=aggregate),expected)
        self.finish('core')
    def chat_tasks(self):
        if not self.chat:return
        for name in ('mt','behavior','rewrite'):
            for seed in ('greedy','1729','3253'):
                tag=name+'-'+seed
                expected=self.report(tag)
                panel={n:self.fetch(DATA/'chat'/self.key/n/(tag+'.json'))['items'] for n in self.names}
                values=b.responses(name,panel,self.key+'-'+tag)
                equal(b.contrasts(values,self.names,self.controls),expected)
                self.finish(tag)
    def judge(self):
        if not self.chat:return
        expected=self.report('judge')
        actual={}
        choices=read(DATA/'choices'/(self.key+'.json'))['methods']
        for rate in ('4.5','3','2.5'):
            for control in dict.fromkeys(('bf16','original','matched',choices[rate]['match'],'strongest')):
                tag=rate+'-vs-'+control
                rows=self.fetch(DATA/'judge'/self.key/(tag+'.json'))['items']
                actual[tag]=b.judge(rows,self.key+'-mt-judge')
        equal(actual,expected)
        self.finish('judge')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tasks',nargs='+',choices=['tokens','core','chat','judge'])
    p.add_argument('--key',choices=KEYS)
    args=p.parse_args()
    for key in [args.key] if args.key else KEYS:
        s=Public(key)
        for tag in args.tasks:getattr(s,'chat_tasks' if tag=='chat' else tag)()

