from unittest import TestCase
from scripts.predictions import changes

class Predictions(TestCase):
    def test_partition(self):
        def row(n,a,b):return dict(n=n,correct=a,matches=b)
        scores=dict(primary=row(20,9,12),teacher_right=row(10,8,8),teacher_wrong=row(10,1,4))
        d=changes(scores)
        self.assertEqual(d,dict(correct_both=8,wrong_same=4,lost=2,gained=1,
                                wrong_different=5,disagreements=8,accuracy_delta_pp=-5))
        perfect=dict(primary=row(20,10,20),teacher_right=row(10,10,10),teacher_wrong=row(10,0,10))
        self.assertEqual(changes(perfect)['disagreements'],0)
        for k,r in [('primary',row(20,10,12)),('teacher_right',row(10,8,7)),
                    ('teacher_wrong',row(10,0,3)),('teacher_wrong',row(10,7,4))]:
            with self.assertRaises(ValueError):changes(dict(scores,**{k:r}))

