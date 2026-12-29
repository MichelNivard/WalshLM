import os,unittest
import numpy as np
from walshlm.chat import render,prompt,dev_cases
from pathlib import Path

class Chat(unittest.TestCase):
    def test_native(self):
        from transformers import AutoTokenizer
        paths=sorted(Path('.local/models').glob('SmolLM2-*-Instruct'))
        if not paths: self.skipTest('requires pinned local tokenizers')
        for path in paths:
            if not (path/'tokenizer.json').exists(): continue
            t=AutoTokenizer.from_pretrained(path,local_files_only=True)
            self.assertEqual((t.eos_token_id,t.pad_token_id),(2,2))
            messages=[dict(role=r,content=c) for r,c in zip(['user','assistant']*2,['Go','Yes','Again','No'])]
            for explicit in (False,True):
                seq=[dict(role='system',content='Stop')]+messages if explicit else messages
                d=render(t,seq)
                n=6 if explicit else 21
                np.testing.assert_array_equal(d.ids[n:],[1,4093,198,6044,2,198,1,520,9531,198,10539,2,198,1,4093,198,22684,2,198,1,520,9531,198,5230,2,198])
                if explicit: np.testing.assert_array_equal(d.ids[:6],[1,9690,198,25725,2,198])
                np.testing.assert_array_equal(d.ids[d.assistant],[10539,5230])
                np.testing.assert_array_equal(np.flatnonzero(d.starts),[n+10,n+23])
                np.testing.assert_array_equal(np.flatnonzero(d.ends),[n+11,n+24])
                np.testing.assert_array_equal(np.flatnonzero(d.weights('assistant')),[n+9,n+22])
                np.testing.assert_array_equal(prompt(t,seq[:-1]),d.ids[:n+23])
                self.assertEqual(d.weights('hybrid',True)[n+10],2.)
                self.assertEqual(d.weights('uniform')[-1],0.)
    def test_cases(self):
        cases=list(dev_cases())
        self.assertEqual(len(cases),96)
        self.assertEqual(len({(g,i) for g,i,m,a in cases}),96)
