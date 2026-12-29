"""The offline test runner may only generate work descriptions from artificial model IDs."""
import unittest
from unittest.mock import patch
from evaluation.campaign import work,command,KEYS,alias,copying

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
                same=job['label']=='matched-3'
                self.assertEqual(dependency['label'],'strongest' if same else 'bf16')
                self.assertEqual(copying('quality',dependency),same)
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
    def test_copy_quality(self):
        key=KEYS[0]
        j=dict(stage='quality',key=key,label='matched-3',split='main')
        src=dict(j,label='strongest')
        entry=self.boards[key]['methods']['strongest']
        row=dict(spec=dict(checkpoint=key,freeze='id',split='main'),method='strongest',
            backend='decoded',artifact=entry['hashes']['packed.safetensors'],items=[5,3])
        with patch('evaluation.campaign.gate',return_value=(None,entry,'id')),patch(
            'evaluation.campaign.read',return_value=row),patch('evaluation.core_run.save_result') as save:
            alias(j,src,'id')
            self.assertEqual(save.call_args.args[1],dict(row,method='matched-3'))
            for field,value in [('key',KEYS[1]),('split','continuity'),('label','bf16')]:
                with self.assertRaises(ValueError):alias(dict(j,**{field:value}),src,'id')
            row['artifact']='other'
            with self.assertRaises(ValueError):alias(j,src,'id')
    def test_reject(self):
        self.boards[KEYS[0]]['methods']['strongest']['run']='different'
        with self.assertRaises(ValueError):work(self.boards,'core')
