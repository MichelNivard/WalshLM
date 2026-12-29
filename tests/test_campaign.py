"""The offline test runner may only generate work descriptions from artificial model IDs."""
import unittest
from evaluation.campaign import work,command,KEYS

class Jobs(unittest.TestCase):
    def setUp(self):
        self.boards={}
        for key in KEYS:
            methods={}
            for name in ['bf16','original','matched','3','2.5','4.5','matched-3']:
                methods[name]=dict(hashes={'packed.safetensors':key+name})
            methods['strongest']=methods['matched-3'].copy()
            self.boards[key]=dict(methods=methods)
    def test_quality(self):
        jobs=work(self.boards,'quality')
        self.assertEqual(len(jobs),64)
        earlier=[]
        for job,dependency in jobs:
            if dependency:
                self.assertIn(dependency,earlier)
                self.assertEqual(dependency['split'],job['split'])
                self.assertEqual(dependency['label'],'bf16')
            self.assertEqual(command(job)[0],'evaluation.tokens')
            earlier.append(job)
    def test_equivalent_controls(self):
        for stage,n in [('core',32),('chat',16),('deployed',4),('judge',2),('rewrite_review',2)]:
            jobs=work(self.boards,stage)
            self.assertEqual(len(jobs),n)
            for job,ref in jobs:
                self.assertTrue(command(job)[0].startswith('evaluation.'))
                if job['label']=='matched-3':self.assertEqual(ref['label'],'strongest')
                else:self.assertIsNone(ref)
                if stage in ('chat','judge','rewrite_review'):self.assertTrue(job['key'].endswith('Instruct'))
    def test_reject(self):
        self.boards[KEYS[0]]['methods']['strongest']['run']='different'
        with self.assertRaises(ValueError):work(self.boards,'core')
