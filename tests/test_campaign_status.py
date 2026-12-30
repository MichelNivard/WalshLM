import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import campaign_status as cs

class Inspect(unittest.TestCase):
    def test_long_log_and_new_session(self):
        with tempfile.TemporaryDirectory() as name:
            log=Path(name)/'core-0-0.log'
            row='begin '+'c'*64+' ignored\n'+'sensors 2500\n'*3000
            for padding in (0,16299,16322):
                log.write_text('a'*padding+'\n'+row+'sensors 3000')
                self.assertEqual(cs.last(log,time.time())['job'],'c'*10)
            log.write_text(row+'123 begin worker\nsensors 3000\n')
            self.assertNotIn('job',cs.last(log,time.time()))
            log.write_text(row+'begin '+'z'*64+' ignored\n')
            self.assertEqual(cs.last(log,time.time())['job'],'c'*10)
            log.write_text(row+'100 exit 0')
            self.assertEqual(cs.last(log,time.time())['status'],'exited')
    def test_receipt(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            spec=dict(stage='quality')
            job=dict(stage='quality',key='test',label='bf16',split='main')
            plan=root/cs.ident(spec)/'plan.json'
            plan.parent.mkdir()
            plan.write_text(json.dumps(dict(spec=spec,tasks=[[job,None]])))
            self.assertEqual(cs.one(plan,time.time())['receipts'],0)
            path=plan.parent/(cs.ident(job)+'.json')
            row=dict(spec=cs.ident(spec),job=job,started=11,ended=31,alias=None,outputs={'irrelevant':'x'})
            path.write_text(json.dumps(row))
            self.assertEqual(cs.one(plan,time.time())['measured']['test/main']['median_s'],20.)
            path.write_text(json.dumps(dict(row,spec='other')))
            with self.assertRaises(ValueError):cs.one(plan,time.time())
            log=root/'quality-0-0.log'
            log.write_text('begin '+cs.ident(job)+' ignored text\nsensors 2500\n')
            sample=cs.last(log,time.time())
            self.assertEqual(sample['job'],cs.ident(job)[:10])
            self.assertNotIn('ignored',str(sample))
            log.write_text('120 exit 1\n')
            self.assertEqual(cs.last(log,time.time())['status'],'failed')
            with patch.object(cs,'ROOT',root):
                self.assertEqual(cs.times(time.time()),{})

