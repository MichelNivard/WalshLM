import unittest,math
import numpy as np
import torch
from walshlm.metrics import score,paired,summarize

class Metrics(unittest.TestCase):
    def test_shift_and_tie(self):
        pred=torch.tensor([[3.,3.],[1.,2.],[3.,1.],[2.,2.]])
        ref=torch.tensor([[1.,2.],[1.,2.],[3.,1.],[2.,2.]])
        r=score(pred,ref,torch.tensor([1,0,1,0]),torch.tensor([1,1,0,1]))
        m=summarize(r)
        self.assertEqual(m['accuracy_pct'],100.)
        self.assertEqual(m['agreement_pct'],50.)
        self.assertAlmostEqual(m['perplexity'],math.sqrt(2*(1+math.exp(-2))),6)
    def test_paired(self):
        a=np.array([[2,1,2,0],[4,2,4,0],[3,4,3,0]])
        b=a.copy()
        b[:,1]+=a[:,0]
        m=paired(a,b,[0,0,1])
        np.testing.assert_allclose(m['interval'][0],100*np.expm1(-1))
        b[0,0]+=1
        with self.assertRaises(ValueError):paired(a,b,[0,0,1])
