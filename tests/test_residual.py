from unittest import TestCase
import numpy as np
from itertools import product
from walshlm import residual as r,codec as c

class Residual(TestCase):
    def test_brute(self):
        rng=np.random.default_rng(108)
        for bits in (8,16):
            d=32//bits
            z=rng.normal(size=(5,32))
            y,q,s=r.codes(z,d,True)
            choices=np.array(list(product(np.arange(4)-1.5,repeat=d)))
            points=np.concatenate((choices-.25,choices+.25))
            for a,b in zip(z.reshape(-1,d),y.reshape(-1,d)):
                self.assertAlmostEqual(np.square(a-b).sum(),np.square(points-a).sum(1).min())
            np.testing.assert_array_equal(y,q-1.5+np.repeat(s*.5-.25,d,axis=1))
    def test_serial(self):
        rng=np.random.default_rng(212)
        for bits in (8,16):
            ids=rng.integers(0,1<<bits,(6,17))
            w=rng.normal(size=(3,64))
            for correction in (False,True):
                blob=r.encode(bits,w,ids,1.,correction)
                self.assertEqual(len(blob),4+6*(8+bits//8*(1+int(correction))))
                got=r.decode(bits,blob,w.shape,correction)
                signs,steps=r.params(bits,ids)
                z=((w.reshape(-1,1,32)*signs)@c.H)/steps
                y,_,_=r.codes(z,32//bits,correction)
                err=np.square((y-z)*steps).sum(2).min(1)
                np.testing.assert_allclose(np.square(got-w).reshape(-1,32).sum(1),err,rtol=1.e-12)
                with self.assertRaises(ValueError):r.decode(bits,blob[:-1],w.shape,correction)
        with self.assertRaises(ValueError):r.params(8,np.array([256]))
        with self.assertRaises(ValueError):r.params(16,np.array([-1]))
