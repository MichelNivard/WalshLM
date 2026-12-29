import unittest,random
from evaluation.auxiliary import lcs_length,rouge,micro,diagnostics,diagnostic_score,verdict,reconcile
from evaluation.core import number,exact,Item,char_scores

class Scoring(unittest.TestCase):
    def test_micro(self):
        r=rouge('First note. Last note','First LAST')
        self.assertEqual((r['overlap'],r['reference'],r['prediction']),(2,4,2))
        self.assertAlmostEqual(micro([r,rouge('b','a')]),.5)
        self.assertEqual(rouge('b','')['f1'],0.)
        rng=random.Random(44)
        for i in range(120):
            a,b=[rng.choices('abcdef',k=rng.randrange(32)) for _ in range(2)]
            d=[0]*(len(a)+1)
            for x in b:
                prev,d=d,[0]
                for j,y in enumerate(a):d.append(prev[j]+1 if x==y else max(d[-1],prev[j+1]))
            self.assertEqual(lcs_length(a,b),d[-1])
    def test_orders(self):
        self.assertEqual(verdict('prefer [[C]]'),0)
        self.assertIsNone(verdict('[[A]] or [[B]]'))
        self.assertIsNone(verdict('A'))
        self.assertEqual(reconcile(1,1)['reversal'],1)
        self.assertEqual(reconcile(-1,1)['outcome'],'loss')
        self.assertEqual(reconcile(1,-1)['outcome'],'win')
        self.assertEqual(reconcile(None,1)['outcome'],'invalid')
        self.assertEqual(reconcile(0,1)['disagree'],1)
    def test_extract(self):
        self.assertEqual(number('#### -2,013.5'),'-2013.5')
        self.assertEqual(number('maybe 2'),'[invalid]')
        self.assertTrue(exact(Item('gsm8k','',(' answer #### 9',),0,1),'examples #### 9'))
        self.assertEqual(char_scores([' hello','XX'],[-5,-4]),[-1,-2])
    def test_turn_metrics(self):
        rows=list(diagnostics())
        self.assertEqual(len(set(x[0] for x in rows)),200)
        for _,_,_,messages,_ in rows:
            self.assertEqual(messages[-1]['role'],'user')
            self.assertEqual([x['role'] for x in messages[::2]],['user']*((len(messages)+1)//2))
        g={'id':6,'site':'x'}
        for text,ok in [('{"site":"x","id":6}',1),('{"site":"x","id":6.0}',0),('{"site":"x","id":1,"id":6}',0)]:
            self.assertEqual(diagnostic_score(text,g,True,[2])['exact'],ok)
        self.assertEqual(diagnostic_score('a\nuser: more','a',False,[1,1])['role_leak'],1)
        self.assertEqual(diagnostic_score('a','a',False,[1])['exact_ended'],0)

