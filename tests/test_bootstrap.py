"""Independent paired-resampling, turn clustering and ratio-of-sums fixtures."""
import unittest
import numpy as np
from evaluation import bootstrap as b

class Bootstrap(unittest.TestCase):
    def test_alignment_and_label_counts(self):
        def row(i,h):return dict(domain='a',origin=str(i),length=2,metrics={'primary':[1,1+h,1-h,0]})
        panel={'bf16':[row(i,0) for i in range(10)],'q':[row(i,i%2) for i in range(10)]}
        d=b.token_panel(panel,['bf16'],'quality',draws=500)
        diff=d['results']['q']['comparisons']['bf16']
        self.assertAlmostEqual(diff['relative_perplexity_pct']['estimate'],100*np.expm1(.5))
        self.assertEqual(diff['accuracy_pp']['ci95'],[0.,0.])
        self.assertEqual(diff['agreement_pp']['estimate'],-50)
        panel['q'].reverse()
        with self.assertRaises(ValueError):b.token_panel(panel,['bf16'],'quality',draws=50)
    def test_strata(self):
        x=np.array([[[1],[0]],[[1],[0]],[[0],[1]]])
        totals=b.resample(x,['a','a','b'],'two',draws=10)
        np.testing.assert_array_equal(totals[:,:,0],np.tile([2.,1.],(11,1)))
        y=b.resample(np.repeat(x,100,axis=0),['a']*300,'many',draws=500)
        self.assertTrue((y.sum(axis=1)==300).all())
        self.assertGreater(y[1:,1].std(),4)
        np.testing.assert_array_equal(y,b.resample(np.repeat(x,100,axis=0),['a']*300,'many',draws=500))
    def test_complementary_turns(self):
        rows=[dict(id=q,category='math',turn=t,outcome='win' if q%2==t%2 else 'loss',
                 reversal=False,disagree=False) for q in range(80) for t in (1,2)]
        d=b.judge(rows,'judge',draws=500)
        self.assertEqual(d['all']['win_equivalent']['ci95'],[.5,.5])
        self.assertLess(d['turn1']['win_equivalent']['ci95'][0],.5)
        self.assertGreater(d['turn2']['win_equivalent']['ci95'][1],.5)
        with self.assertRaises(ValueError):b.judge(rows+rows[:1],'judge',draws=50)
    def test_aggregate(self):
        inputs={k:dict(score=np.full((2,1),v)) for k,v in [
            ('arc:easy',1.),('arc:challenge',0.),('bbh:a',0.),('bbh:b',0.),('bbh:c',0.),('ifeval',1.)]}
        self.assertAlmostEqual(b.combine(inputs)['mean'][0,0],.5)
        def item(i,x):
            d=dict(id=i,index=i)
            for w in ('loose','strict'):
                d['inst_level_'+w+'_acc']=x
                d['prompt_level_'+w+'_acc']=min(x)
            return d
        p={'a':[item(0,[0,0,1]),item(1,[1])]}
        self.assertEqual(b.task_panel('ifeval',p,'i',100)['score'][0,0],.5)
    def test_micro(self):
        p={'a':[dict(id=i,category='c',turn=1,ended=1,truncated=0,empty=0,overlap=int(i==1),
                reference=i,prediction=i) for i in [1,9]]}
        self.assertAlmostEqual(b.responses('rewrite',p,'m',draws=10)['micro_rouge_l'][0,0],.1)
