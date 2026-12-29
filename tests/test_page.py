import numpy as np
import unittest
from walshlm import page,variable,codec,wide

class TestPage(unittest.TestCase):
    def test_roundtrip(self):
        rng=np.random.default_rng(576)
        for mode in ('w2','w4','pair'):
            xs=rng.normal(size=(33,32,32))
            ids=rng.integers(0,1<<page.WIDTH)
            ext=np.zeros((33,32),dtype=int)
            for n in range(33):
                ext[n,rng.permutation(32)[:n]]=rng.integers(1,17,size=n)
            q=codec.symbols(mode,(xs/np.exp2(ext[:,:,None]/3)).reshape(-1,32),ids.ravel(),.125)
            data=page.pack(mode,.125,ids,q,ext)
            self.assertEqual(len(data),4+33*32*codec.BLOCK_BYTES[mode])
            p,e,b=page.parse(mode,data)
            np.testing.assert_array_equal(p,ids)
            np.testing.assert_array_equal(e,ext)
            y=page.decode(mode,data).reshape(33,32,32)
            for j in range(33):
                ref=variable.write(mode,xs[j],.125,ids[j],ext[j])
                self.assertEqual(data[4+j*len(ref):4+(j+1)*len(ref)],ref)
                np.testing.assert_allclose(y[j],variable.decode(mode,ref,.125)[0],atol=1.e-12)
    def test_fixed_wide(self):
        ids=np.arange(65536)
        counts=np.bincount(wide.slots(ids))
        np.testing.assert_array_equal(counts,np.array([4096]*15+[1024]+[256]*12))
