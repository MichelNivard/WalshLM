import json,tempfile,unittest
from pathlib import Path
from scripts.storage import spans,safe,reconcile
from walshlm.queue import sha

class Storage(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file=Path(tmp.name)/'weights.safetensors'
        self.src=dict(weights=32,unique_parameters=42,projections=1)
    def write(self,kind='BF16',amount=64,gap=0):
        offset=20+gap
        t={'model.embed_tokens.weight':dict(dtype='BF16',shape=[5,2],data_offsets=[0,20]),
           'model.layers.0.mlp.down_proj.weight':dict(dtype=kind,shape=[amount] if kind=='U8' else [1,32],
                  data_offsets=[offset,offset+amount])}
        data=json.dumps(t).encode()
        self.file.write_bytes(len(data).to_bytes(8,'little')+data+bytes(offset+amount))
        return 8+len(data)
    def test_denominators(self):
        self.write()
        original,_=spans(self.file)
        d=safe(self.src,self.file,sha(self.file),'bf16')
        self.assertEqual(d['tensor_bpw'],16.)
        header=self.write('U8',14)
        q=safe(self.src,self.file,sha(self.file),'w2-page',original)
        self.assertEqual(q['projection_bpw'],3.5)
        self.assertEqual(q['matrix_scales_included_bytes'],4)
        self.assertEqual(q['other_tensor_bytes'],20)
        self.assertEqual(q['file_bpw'],8*(34+header)/42)
        with self.assertRaises(ValueError):safe(self.src,self.file,sha(self.file),'pair',original)
    def test_corruption(self):
        self.write(gap=1)
        with self.assertRaises(ValueError):spans(self.file)
        self.write()
        with self.file.open('ab') as f:f.write(bytes(2))
        with self.assertRaises(ValueError):spans(self.file)
        with self.assertRaises(ValueError):reconcile(self.src,'nv',22,20,10,53,'a'*64,{'nv':1})
