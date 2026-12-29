import unittest,struct
import numpy as np
from walshlm.codec import *

class TestCodec(unittest.TestCase):
    def test_rounding(self):
        for v in (F4,F8):
            np.testing.assert_array_equal(round_even((v[1:]+v[:-1])*.5,v),np.arange(len(v)-1)+np.arange(len(v)-1)%2)
        for bits in (2,4,5,8,9):
            x=np.arange(1<<bits).repeat(8).reshape(-1,8)
            np.testing.assert_array_equal(unpack_bits(pack_bits(x,bits),bits),x)
        np.testing.assert_array_equal(pack_bits(np.array([[0,1,2,3]]),2),[[228]])
        with self.assertRaises(ValueError): pack_bits(np.array([[3,4,1,2]]),2)
    def test_blocks(self):
        rng=np.random.default_rng(42)
        for mode,size in BLOCK_BYTES.items():
            for n in (1,31,32,33,576,1536,2048,8192):
                w=rng.normal(size=(2,n)).astype('f')
                w[0]=0
                w[-1,-1]=100.
                count=len(blocks(mode,w))
                ids=None if mode=='nv' else rng.integers(0,256 if mode=='d4x' else 65536,count)
                blob=encode(mode,w,ids)
                self.assertEqual(len(blob),4+size*count)
                y=decode(mode,blob,w.shape)
                self.assertEqual(y.shape,w.shape)
                self.assertTrue(np.isfinite(y).all())
                with self.assertRaises(ValueError): decode(mode,blob[:-1],w.shape)
                if mode=='nv': self.assertEqual(abs(y[0]).sum(),0)
    def test_nv(self):
        np.testing.assert_equal(F8[[0,1,-1]],[0,2**-9,448])
        v=np.tile(F4,2)[None,:]
        b=encode('nv',v)
        np.testing.assert_allclose(decode('nv',b),v)
        np.testing.assert_equal(decode('nv',encode('nv',np.zeros((1,16)))),np.zeros((1,16)))
    def test_d4(self):
        for n in (256,512):
            d=lattice(n)
            self.assertEqual(len(np.unique(d,axis=0)),n)
            np.testing.assert_array_equal(d.sum(1)%2,0)
            np.testing.assert_array_equal(d.sum(0),0)
