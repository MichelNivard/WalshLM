import unittest
from scripts.tile_stats import audit
from runtime.tuning import candidate

def sample(series):
    from statistics import median
    return dict(event_ms=[[val]*3 for val in series],error=.0001,round_medians_ms={'median':median(series)})

class TestStats(unittest.TestCase):
    def test_omissions(self):
        v={'0':sample([3]*11),'1':sample([2]*8+[4]*3),'2':sample([2.9]*11)}
        r=candidate(v,'hip')
        d=audit(v,r,'0')
        self.assertEqual(d['retained'],3)
        self.assertEqual(d['ratio'],1.5)
        self.assertEqual(d['omit_each_ratio'],1.)
        with self.assertRaises(ValueError):audit(v,dict(r,selected='2'),'0')
        r['stats']['1']['wins']=9
        with self.assertRaises(ValueError):audit(v,r,'0')
    def test_clear(self):
        v={'v2':sample([10]*11),'v1':sample([7]*11)}
        r=candidate(v,'triton')
        d=audit(v,r,'v2')
        self.assertEqual(d['retained'],11)
        self.assertEqual(d['ratio'],d['omit_each_ratio'])

