from unittest import TestCase
import numpy as np
from scripts.range_overlap import recover,compare
from walshlm import page,codec,wide

class Overlap(TestCase):
    def test_selectors(self):
        for kind in ('w4','w2','pair'):
            raw=np.zeros((65536,codec.BLOCK_BYTES[kind]),'u1')
            ids=np.arange(65536,dtype='i4')
            raw[:,0]=ids%256
            raw[:,1]=ids//256
            blob=np.r_[np.zeros(4,'u1'),raw.ravel()]
            np.testing.assert_array_equal(recover(kind+'-wide',blob),np.maximum(0,wide.slots(ids)-15))
    def test_flags(self):
        rng=np.random.default_rng(433)
        x=rng.normal(size=(33*32,32))
        ex=np.zeros((33,32),dtype=int)
        for k,r in enumerate(ex):r[rng.permutation(32)[:k]]=rng.integers(1,17,size=k)
        ids=rng.integers(0,1<<page.WIDTH)
        for kind in ('w4','w2','pair'):
            codes=codec.symbols(kind,x,ids.ravel(),.1)
            raw=np.frombuffer(page.pack(kind,.1,ids,codes,ex),'u1')
            y=recover(kind+'-page',raw)
            np.testing.assert_array_equal(y,ex.ravel())
            self.assertEqual(compare(y,y)['same_extension'],528)
            self.assertIsNone(compare(y[:32],y[:32])['jaccard'])
            self.assertEqual(compare(np.array([0,2,1,1]),np.array([3,3,1,0]))['jaccard'],.5)
