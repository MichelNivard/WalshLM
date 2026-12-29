from unittest import TestCase
from scripts import audit_lock as a

class Audit(TestCase):
    def setUp(self):
        self.key='SmolLM2-135M'
        self.d=a.read(a.ROOT/'choices'/(self.key+'.json'))
        self.e=self.d['methods']['4.5']
        self.reg=a.read(a.ROOT/'registry.json')
        treatment=dict(self.e['signature'])
        rid=self.e['runs']['1729']
        self.m=dict(kind='fit',run=rid,projection_bytes=self.e['projection_bytes'],
            mode=treatment.pop('mode'),keep=treatment.pop('keep'),seed=1729,
            treatment=dict(treatment,seed=1729),hashes={'packed.safetensors':self.reg[rid]['artifact_sha256']})

    def test_draw(self):
        def check(**kw):
            a.fit(self.key,'4.5',dict(self.m,**kw),self.d,self.reg)
        check()
        for bad in [dict(run=self.e['runs']['3253']),dict(seed=3253),dict(hashes={'packed.safetensors':'0'*64}),
                    dict(keep=32),dict(treatment=dict(self.m['treatment'],A=1))]:
            with self.assertRaises(ValueError):check(**bad)
        self.d['methods'][self.e['match']]['signature']['A']=1
        with self.assertRaises(ValueError):check()

    def test_public_indices(self):
        pairs=a.read(a.ROOT/'split-reproduction.json')['arrays']['splits']['digests']
        files={}
        for item in a.read(a.ROOT/('split-'+self.key+'.json'))['splits']:
            if not item['set'].startswith('test-'):continue
            checksums=[r['json'] for r in pairs if r['npy']==item['sha256']]
            files[item['set']]=dict(index=checksums[0],tokens=item['sha256'])
        self.assertEqual(a.splits(self.key,files),1007042)
        left,right=files.values()
        left['index']=right['index']
        with self.assertRaises(ValueError):a.splits(self.key,files)
        with self.assertRaises(ValueError):a.splits(self.key,{})

