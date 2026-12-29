import unittest
from scripts.judge_probe import analyze,PROBES
from evaluation.rewrite_review import PROBES as EDITS

class Controls(unittest.TestCase):
    def test_orders(self):
        items=[dict(id=f'{k}-{turn}-{flip}') for k,*_ in PROBES for turn in (1,2) for flip in range(2)]
        answers=[dict(text=v,truncated=False,length=12) for v in
            ('[[A]]','[[B]]','[[B]]','[[B]]','[[C]]','[[A]]','[[A]] [[B]]','[[A]]')]
        review=[dict(id=i) for i in range(len(EDITS))]
        edits=[dict(text='{}',truncated=False) for x in review]
        edits[0]['text']='{"omission":false,"addition":false,"missing_quote":"","added_quote":""}'
        q=analyze(items,review,answers,edits)
        self.assertEqual([x['outcome'] for x in q['pairs']],['win','tie','tie','invalid'])
        self.assertEqual(q['pairs'][1]['reversal'],1)
        self.assertEqual(sum(r['correct'] for r in q['edits']),1)
