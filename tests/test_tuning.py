from unittest import TestCase
from statistics import median
from runtime.tuning import candidate,emit

def sample(series,error=0.):
    return dict(error=error,event_ms=[[t-.01,t,t+.01] for t in series],round_medians_ms={'median':median(series)})

class Choice(TestCase):
    def test_gate(self):
        rows={'0':sample([1.]*11),'1':sample([.6]*7+[1.1]*4),'2':sample([.96]*11)}
        self.assertEqual(candidate(rows,'hip')['selected'],'0')
        rows['2']=sample([.91]*8+[1.4]*3)
        self.assertEqual(candidate(rows,'hip')['selected'],'2')
        rows['1']=sample([.82]*11)
        self.assertEqual(candidate(rows,'hip')['selected'],'1')
        rows['2']['error']=.02
        with self.assertRaises(ValueError):candidate(rows,'hip')
    def test_guard(self):
        with self.assertRaises(ValueError):candidate({'v2':sample([2.]*10)},'triton')
        with self.assertRaises(ValueError):candidate({'v2':sample([0.]*11)},'triton')
        rows={'hip':dict(rows=[dict(mode='pair-page',batch=1,selected='2',output=576,input=576)]),
              'triton':dict(rows=[dict(mode='w4',batch=4,selected='tile32',pilot='v2',shape=[32,16,2,4],output=576,input=576)])}
        code=emit(rows)
        self.assertIn('GGML_TYPE_WALSH_PAIR_PAGE',code['runtime/choices.h'])
        self.assertIn('32, 16, 2, 4',code['walshlm/tiles.py'])
