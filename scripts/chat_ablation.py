"""Common dialogue calibration comparisons at fixed input count and raw residual loss."""
from pathlib import Path
from scripts.range_report import contrasts
from walshlm.queue import atomic,read,sha
from walshlm.ranking import effect

KEY='SmolLM2-135M-Instruct'
MODES=('nv','w4','pair','w2')
SETTINGS={
    'dialogue':('uniform',False,False,'default'),
    'prose':('uniform',True,False,'default'),
    'mixture':('uniform',False,False,'mixed'),
    'teacher':('uniform',False,False,'continuations'),
    'assistant':('assistant',False,False,'default'),
    'hybrid':('hybrid',False,False,'default'),
    'boundaries':('hybrid',False,True,'default'),
    'attention':('attention',False,False,'default'),
    'shuffled':('shuffled',False,False,'default')}

def collect():
    root=Path('.local/grid')/KEY
    reports=Path('results/dev/fitted')/KEY
    initial=Path('results/dev/initial')/KEY
    refs={f:read(initial/(t+'.json')) for f,t in [('bf16','bf16'),('original','nv')]}
    by={}
    for folder in ('cross','chat','chat-extra','r2'):
        for p in (root/folder).glob('*.json'):
            x=read(p)
            t=x['recipe']
            if t.get('a',1)!=1 or t.get('b',1)!=1 or t.get('mix',0)!=0:continue
            rid=x['id']
            run=Path('.local/runs')/rid
            cfg=read(run/'spec.json')['config']
            if cfg.get('radial') or cfg.get('nonlinear'):continue
            expected=dict(seed=1729,mix=0.,key=KEY,passes=1,metric='full',A=1,B=1,damp=0.,shrink=0.)
            if any(cfg[k]!=v for k,v in expected.items()):raise ValueError('settings')
            label,=[k for k,s in SETTINGS.items() if s==(cfg['weighting'],cfg.get('prose',False),
                    cfg.get('emphasis',False),cfg.get('variant','default'))]
            if (cfg['mode'],label) in by:raise ValueError('ambiguous fit')
            report=reports/(rid+'.json')
            if sha(report)!=x['result_sha'] or rid in read(Path('results/superseded.json')):raise ValueError('scores')
            unit=read(run/'u-00000000.json')['metrics']
            if 'supervised' not in unit:
                from walshlm.train import input_weights
                from walshlm.data import calibration
                if folder not in ('cross','chat'):raise ValueError('missing weights')
                data=calibration(KEY,1729,8192,cfg.get('prose',False))
                weights=input_weights(cfg,data)
                if (len(weights)!=unit['input_tokens'] or
                        sum(int(x[:,1].sum()) for _,x in data)!=unit['assistant_tokens']):raise ValueError('different inputs')
                unit.update(supervised=int((weights>0).sum()),weight_mass=float(weights.sum(dtype='d')))
            counts={k:unit[k] for k in ('input_tokens','assistant_tokens','supervised','weight_mass')}
            counts['weight_source']='recalculated' if folder in ('cross','chat') else 'training log'
            if counts['input_tokens']!=8192:raise ValueError('different budget')
            by[cfg['mode'],label]=(read(report),counts)
    rows=[]
    def concise(o):return {k:o[k] for k in ('method','artifact','total','primary','generated_scores')}
    for m in MODES:
        baseline=by[m,'dialogue'][0]
        anchor=by['nv','dialogue'][0]
        for label in SETTINGS:
            row,counts=by[m,label]
            nv,control=by['nv',label]
            if counts!=control:raise ValueError(('mismatched supervision',counts,control))
            comparisons={'dialogue':baseline,'matched':nv,**refs}
            if label in ('boundaries','attention','shuffled'):comparisons['hybrid']=by[m,'hybrid'][0]
            if label=='attention':comparisons['shuffled']=by[m,'shuffled'][0]
            rows.append(dict(mode=m,condition=label,counts=counts,fit=concise(row),matched=concise(nv),
                contrasts={k:contrasts(row,v) for k,v in comparisons.items()},
                change_beyond_control=effect([(1,row),(-1,baseline),(-1,nv),(1,anchor)])))
        print(m,'verified',len(rows),flush=True)
    atomic(Path('results/chat-ablation.json'),dict(key=KEY,seed=1729,split='development',
        settings=SETTINGS,rows=rows,references={k:concise(v) for k,v in refs.items()},script=sha(__file__)))
if __name__=='__main__':collect()
