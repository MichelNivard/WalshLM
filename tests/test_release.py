"""Offline release tests with deliberately incomplete and changed artifacts."""
import hashlib
from pathlib import Path
import tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
from release import anonymous as a, publish as p, prepare as pack
from release.verify import checksums

class Response:
    def __init__(self,data,start):
        self.headers={'Content-Range':f'bytes {start}-{len(data)-1}/{len(data)}'}
        self.status_code=206
        self.buf=data[start:]
    def iter_content(self,n):
        for i in range(0,len(self.buf),n):yield self.buf[i:i+n]
    def __enter__(self):return self
    def __exit__(self,*args):pass

class Releases(unittest.TestCase):
    @patch('release.scorecard.panel',return_value='### Task scores\n\n')
    def test_card_examples(self,panel):
        meta=dict(mode='pair-page',projections=list(range(168)),projection_count=1610612736,
            projection_bytes=603980448,params=1700000000,file_bytes=807000000)
        metrics=dict(perplexity=1.,matches=1,n=1,agreement_pct=100.,correct=1,accuracy_pct=100.)
        for k in pack.LARGE:
            text=pack.card(k,'3',meta,dict(file_bytes=806999999,file_bits_per_parameter=3.8),
                dict(loader='e'*40,source_revision='a'*40,run='7'*64),
                {label:metrics for label in ('BF16','Original NVFP4','Matched NVFP4','Strongest NVFP4','WalshLM')},False)
            for s in ('3.0000033 bits','--kernel 3',pack.repo(k,'3'),'/runtime/README.md',
                      'Original NVFP4','--chat' if k.endswith('Instruct') else '--prompt',
                      'llama-cli' if k.endswith('Instruct') else 'llama-completion'):
                self.assertIn(s,text)
            self.assertNotIn('.local/',text)
            self.assertIn('### Task scores',text)
            self.assertEqual(panel.call_args.args[:3],(k,'3','e'*40))
    def test_hashes_and_ownership(self):
        names={p.repo(*x) for x in p.ALL}
        self.assertEqual(len(names),6)
        name=min(names)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'x').write_bytes(b'test')
            sig=p.manifest(root,['x'])
            item=SimpleNamespace(rfilename='x',blob_id=sig['x']['git'],size=4,lfs=None)
            m=SimpleNamespace(sha='a'*40,author=p.OWNER,id=name,private=False,gated=False,siblings=[item])
            self.assertEqual(p.match(m,name,sig),m.sha)
            item.lfs=SimpleNamespace(sha256=sig['x']['sha256'])
            self.assertEqual(p.match(m,name,sig),m.sha)
            item.lfs.sha256='f'*64
            with self.assertRaises(ValueError):p.match(m,name,sig)
            m.author='changed'
            with self.assertRaises(ValueError):p.own(m,name)
            m.author=p.OWNER
            m.private=True
            with self.assertRaises(ValueError):p.own(m,name)
        with self.assertRaises(ValueError):p.repo('SmolLM2-135M','4.5')
        with self.assertRaises(ValueError):p.repo('SmolLM2-1.7B','2')

    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/'SHA256SUMS').write_text('0'*64+'  ../test\n')
            with self.assertRaises(ValueError):checksums(path)
            (path/'SHA256SUMS').write_text('')
            with self.assertRaises(ValueError):pack.privacy(path)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'data'
            buf=b'a'*(32*2**20)+b'xyz'
            (path.parent/'.data.part').write_bytes(buf[:17])
            row=dict(bytes=len(buf),sha256=hashlib.sha256(buf).hexdigest())
            with patch.object(a,'get',return_value=Response(buf,17)) as call:
                a.fetch_one(None,'test',path,row)
                self.assertEqual(call.call_args.args[2],{'Range':f'bytes=17-{len(buf)-1}'})
                a.fetch_one(None,'test',path,row)
                self.assertEqual(call.call_count,1)
                path.write_bytes(b'changed')
                with self.assertRaises(ValueError):a.fetch_one(None,'test',path,row)
            self.assertEqual(call.call_count,1)
