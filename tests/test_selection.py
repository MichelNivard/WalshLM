import unittest
from scripts.candidates import signature,counterpart,rate
from scripts.stability import shortlist,decision
from runtime.measure import wide_schedule
from walshlm.queue import ident

class Selection(unittest.TestCase):
    def test_schedule(self):
        models=[dict(label=k) for k in range(5)]
        sched=wide_schedule(models,False)
        self.assertEqual(len(sched),135)
        self.assertEqual(sched,wide_schedule(models,False))
        self.assertEqual(len({ident(c) for c in sched}),135)
        for i in range(0,len(sched),5):
            self.assertEqual(sorted(x['label'] for x in sched[i:i+5]),list(range(5)))
        self.assertEqual(len(wide_schedule(models,True)),5)

    def test_common_draws(self):
        key='SmolLM2-135M-Instruct'
        def scores(seed,s,success,nll):
            gen=[dict(family=g,index=i,success=i<success) for i in range(32) for g in 'abc']
            t=dict(nll=nll,perplexity=2.,accuracy_pct=50.,agreement_pct=80.)
            return dict(key=key,split='development',generation=gen,primary=success/32,method=s+str(seed),
                generated_scores={},artifact=ident([s,seed]),total=t)
        entries={}
        def add(m,success,nll):
            s=ident(m)
            draws={k:scores(k,s,success if k==1729 else success-1,nll) for k in [1729,3253,5051]}
            entries[s]=dict(method=m,rate=rate(m),bytes=1200,runs={k:d['method'] for k,d in draws.items()},
               scores=draws,eligible=True)
        for mode in ('w4','w2','pair-page'):
            x=signature(dict(mode=mode,keep=128))
            add(x,18,1.)
            add(counterpart(x),21,.95)
            add(dict(x,prose=True),26,.99)
            add(dict(counterpart(x),prose=True),22,.95)
            add(dict(x,keep=32),6,.81)
        panel=shortlist(key,entries)
        speeds={s:dict(artifact=entries[s]['scores'][1729]['artifact'],run=rid,median_ms=7.,repeats=7)
            for s,rid in panel['release_runs'].items()}
        board=decision(key,entries,panel,speeds)
        d=board['methods']
        self.assertEqual(d['3']['signature']['mode'],'pair-page')
        self.assertEqual(d['3']['match'],'matched')
        self.assertFalse(d['3']['signature']['prose'])
        self.assertEqual(d['nll-3']['signature']['keep'],32)
        self.assertTrue(d['strongest']['signature']['prose'])
        self.assertEqual(board['release_seed'],1729)
        first=next(iter(speeds))
        old=speeds[first]['artifact']
        speeds[first]['artifact']='changed'
        with self.assertRaises(ValueError):decision(key,entries,panel,speeds)
        speeds[first]['artifact']=old
        del entries[d['3']['signature_id']]['runs'][3253]
        with self.assertRaises(ValueError):decision(key,entries,panel,speeds)

