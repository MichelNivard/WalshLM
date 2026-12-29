import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import torch
from walshlm.queue import Run, launch

class Checkpoints(unittest.TestCase):
    def test_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=dict(job='restart_fixture',seed=1729,layers=5,test_id=tmp)
            dest=Path(tmp)/'config.json'
            dest.write_text(json.dumps(cfg))
            cmd=[sys.executable,'-m','walshlm.queue']
            p=subprocess.run(cmd+['launch',str(dest)],env=dict(os.environ,WALSH_TEST_CRASH='1'))
            self.assertEqual(p.returncode,37)
            r=launch(cfg)
            self.assertEqual(r.verify(),2)
            subprocess.run(cmd+['resume',r.path.name],check=True)
            subprocess.run(cmd+['verify',r.path.name],check=True)
            self.assertEqual(r.verify(True),5)
            clean=launch(dict(cfg,replicate=True))
            clean.execute()
            for k,v in r.load().items(): self.assertTrue(torch.equal(v,clean.load()[k]))
            self.assertNotEqual(clean.path,r.path)
            import shutil
            with (r.path/'u-00000001.safetensors').open('ab') as f: f.write(b'bad')
            with self.assertRaises(RuntimeError): r.verify()
            for path in (r.path,clean.path): shutil.rmtree(path)
