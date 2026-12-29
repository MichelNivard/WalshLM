from unittest import TestCase
from itertools import product
from scripts.chat_tables import reduce,votes,estimate,index
from evaluation.auxiliary import rouge,reconcile,diagnostic_score
from evaluation.chat_run import summary
from evaluation.judge import summarize

class PublicChat(TestCase):
    def setUp(self):
        self.items=[dict(id=i,category='edit' if i%2 else 'count',turn=1,tokens=6,empty=0,
            ended=1,truncated=0,prompt_tokens=7) for i in range(4)]
    def test_micro(self):
        rows=[dict(x,**rouge('red and blue',s)) for x,s in zip(self.items,['red blue','red','x y z',''])]
        self.assertEqual(reduce('rewrite',rows,4)[0],summary('rewrite',rows))
        rows[3]['overlap']=1
        with self.assertRaises(ValueError):reduce('rewrite',rows,4)
    def test_json(self):
        a=[]
        for i,r in enumerate(self.items):
            gold={'id':4} if i%2 else 'hello'
            a.append(dict(r,history='short' if i<2 else 'long',
                **diagnostic_score('{"id":4}' if i==1 else 'hello',gold,i!=0,[1]*7)))
        self.assertEqual(reduce('behavior',a,4)[0],summary('behavior',a))
        a[0]['exact_ended']=1
        with self.assertRaises(ValueError):reduce('behavior',a,4)
    def test_votes(self):
        rows=self.items+[dict(x,turn=2) for x in self.items]
        self.assertEqual(reduce('mt',rows,4)[0],summary('mt',rows))
        with self.assertRaises(ValueError):reduce('mt',rows[:-1],4)
        records=[dict(id=i,category='math',turn=turn,reference=True,votes=[x,y],truncated=[False,False],
            **reconcile(x,y)) for i,(x,y) in enumerate(product([1,-1,0,None],repeat=2)) for turn in (1,2)]
        self.assertEqual(votes(records,index(records),['math']),summarize(records))
        records[0]['outcome']='win'
        with self.assertRaises(ValueError):votes(records,index(records),['math'])
    def test_denominator(self):
        rec=dict(x=dict(estimate=None,ci95=None,valid_draws=0))
        self.assertIsNone(estimate(rec,'x',None,1)['value'])
        rec['x']['valid_draws']=5
        with self.assertRaises(ValueError):estimate(rec,'x',None,1)
