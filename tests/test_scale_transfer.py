import unittest
from scripts.scale_transfer import compared
from paper.range_plot import main

class RangeChecks(unittest.TestCase):
    def test_plots(self):main(True)
    def test_pairs(self):
        def make(order,chosen):
            return dict(key='SmolLM2-1.7B-Instruct',split='development',
                items=[dict(id=i,source='a',stats=[2,2.,1,1]) for i in [3,1]],
                generation=[dict(family=g,index=i,success=int(i in chosen)) for g in 'abc' for i in order],
                primary=len(chosen)/32)
        a=make(range(32),[2,4,5])
        b=make(range(31,-1,-1),[1,2])
        d=compared(a,b)
        self.assertEqual(d['counts'],dict(both=3,neither=84,only_page=6,only_wide=3))
        self.assertEqual(d['primary']['gain'],3/96)
        b['generation'][0]['index']=1
        with self.assertRaises(ValueError):compared(a,b)
