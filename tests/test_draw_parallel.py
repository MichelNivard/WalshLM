from unittest import TestCase
from scripts.draw_parallel import KEY,next_trial

class DrawPlanning(TestCase):
    def test_interleaving(self):
        def control(x):return 'nv' if x!='special' else 'other'
        def new(t):return dict(runs={1729:'old'+t},method=t,eligible=True)
        entries={t:new(t) for t in ['a','b','nv','special','other']}
        panel=dict(key=KEY,seeds=[1729,3253],treatments=['a','b','special'],
                   release_runs={k:e['runs'][1729] for k,e in entries.items()})
        def pick():return next_trial(panel,entries,str,control)
        self.assertEqual(pick(),('special','special'))
        entries['special']['runs'][3253]='new'
        self.assertEqual(pick(),('other','other'))
        entries['other']['runs'][3253]='new'
        self.assertEqual(pick(),('b','b'))
        entries['nv']['runs'][3253]='new'
        self.assertIsNone(pick())
        entries['a']['runs'][1729]='wrong'
        with self.assertRaises(ValueError):pick()
