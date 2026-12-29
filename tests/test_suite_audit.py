from unittest import TestCase
from scripts.suite_audit import restricted
from scripts.suite_page import labels
from scripts.quality_tables import KEYS

class Suites(TestCase):
    def test_strict_item_schema(self):
        parts=dict(id='a'*64,index=7,input_tokens=20,budget=40,dropped=0,shots=[])
        choice=dict(parts,correct=0,choice=0,choices=3,tied=0,dropped_pairs=0)
        restricted('arc:easy',choice)
        text=dict(parts,tokens=19,finish='eos',truncated=False,empty=0)
        math=dict(text,correct=1,invalid=0,shots=[5,4,3,2,1])
        restricted('gsm8k',math)
        follow=dict(text,families=['keywords:existence'],inst_level_strict_acc=[1],inst_level_loose_acc=[1],
                    prompt_level_strict_acc=1,prompt_level_loose_acc=1)
        restricted('ifeval',follow)
        for k,r in [('piqa',dict(choice,id='q')),('piqa',dict(choice,answer='q')),
                    ('gsm8k',dict(math,shots=['q'])),('gsm8k',dict(math,tokens=[1])),
                    ('ifeval',dict(follow,families=['question text'])),('ifeval',dict(follow,inst_level_strict_acc=[]))]:
            with self.assertRaises(ValueError):restricted(k,r)
    def test_control_labels(self):
        for key in KEYS:
            names,links=labels(key)
            self.assertEqual(len(set(names.values())),len(names))
            self.assertEqual(sum('★' in n for n in names.values()),1)
            for tag,letter in links.items():
                self.assertIn(tag,names)
                self.assertIn('NVFP4 '+letter,[x.removesuffix(' ★') for x in names.values()])

