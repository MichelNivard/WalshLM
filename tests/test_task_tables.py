from unittest import TestCase
from scripts.task_tables import reduce
from evaluation.core_run import summary

class PublicTasks(TestCase):
    def setUp(self):
        self.items=[dict(id=str(i),index=i,input_tokens=17,budget=0,shots=[],dropped=0) for i in range(3)]
        self.plan=dict(prompts=3,input_tokens=51,truncated_input_tokens=0,shots_0=3,max_generated_tokens_sum=0)
    def test_choice(self):
        rows=[dict(x,choices=3,choice=0,correct=int(i>0),tied=0,dropped_pairs=0) for i,x in enumerate(self.items)]
        expected=dict(self.plan,choices=9,truncated_pairs=0)
        self.assertEqual(reduce('piqa',dict(items=rows),expected),summary('piqa',rows))
        rows[1]['choice']=3
        with self.assertRaises(ValueError):reduce('piqa',dict(items=rows),expected)
    def test_generation(self):
        rows=[dict(x,budget=10,correct=i%2,finish='eos',empty=False,tokens=8,truncated=False,invalid=0)
            for i,x in enumerate(self.items)]
        expected=dict(self.plan,max_generated_tokens_sum=30)
        self.assertEqual(reduce('gsm8k',dict(items=rows),expected),summary('gsm8k',rows))
        for i,r in enumerate(rows):
            r.update(families=['a','b'] if i else ['a'],inst_level_strict_acc=[1,0] if i else [1],
                prompt_level_strict_acc=int(i==0),inst_level_loose_acc=[1,1] if i else [1],prompt_level_loose_acc=1)
        self.assertEqual(reduce('ifeval',dict(items=rows),expected),summary('ifeval',rows))
        rows[0]['prompt_level_loose_acc']=0
        with self.assertRaises(ValueError):reduce('ifeval',dict(items=rows),expected)
