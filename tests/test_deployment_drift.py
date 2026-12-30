"""Accept ties and the protocol boundary, catch changed decisions above it."""
import unittest
import torch
from evaluation.deployed import drift,pooled,absolute_positions
from scripts.deployment_tables import verify_drift,paired,roster

class Drift(unittest.TestCase):
    def test_inclusive_edges_and_ties(self):
        ref=torch.tensor([[m,0.,-1.] for m in (0.,.05,.1,.25,.5,1.,2.)])
        y=ref.clone()
        y[:,1]=3.
        y[-1]=ref[-1]
        r=drift(y,ref)
        self.assertEqual([2,1,1,1,1,1],r['counts'])
        self.assertEqual([2,1,1,1,1,0],r['changes'])
        self.assertEqual(r['largest'],1.)
        self.assertEqual(r['above_half'],1)
        self.assertTrue(r['flag'])
        self.assertEqual(drift(ref,ref)['flips'],0)
        self.assertFalse(drift(ref,ref)['flag'])
        parts=[drift(y[:3],ref[:3]),drift(y[3:],ref[3:])]
        self.assertEqual(pooled(parts),r)
        verify_drift(r,7,parts)
        with self.assertRaises(ValueError):verify_drift(dict(r,flag=False),7,parts)
        with self.assertRaises(ValueError):verify_drift(dict(r,largest=.5),7,parts)
        with self.assertRaises(ValueError):verify_drift(r,7,parts[:1])
        self.assertAlmostEqual(r['relative_rms'],float((y-ref).norm()/ref.norm()),places=6)

    def test_margin_flag_is_independent_of_rms(self):
        for delta,flag in [(.5,False),(.5001,True)]:
            ref=torch.tensor([[delta,0.,-100.]])
            y=torch.tensor([[delta,1.,-100.]])
            r=drift(y,ref)
            self.assertLess(r['relative_rms'],.02)
            self.assertEqual(r['flag'],flag)
        for t in (torch.zeros(3,3),torch.full((3,3),float('nan'))):
            with self.assertRaises(ValueError):drift(t,t)

    def test_shifted_position_bins(self):
        for j,k in [(512,'513_2048'),(1536,'513_2048'),(2048,'2049_plus')]:
            m={'positions_1_4':[2,4,0,1],'full':[8,33,1,3],'primary':[5,22,0,1]}
            absolute_positions(m,j)
            self.assertEqual(m['positions_1_4'],[0]*4)
            self.assertEqual(m['positions_'+k],m['primary'])
            with self.assertRaises(ValueError):absolute_positions(m,j+1)

    def test_followup_and_initial_prompts(self):
        first=dict(id=5,turn=1,prompt='first',reply='hello')
        second=dict(first,turn=2,prompt='with history',reply='ok')
        ref=[first,second]
        self.assertEqual(paired([dict(first,reply='hi'),dict(second,prompt='changed')],ref),(1,1))
        with self.assertRaises(ValueError):paired([dict(first,prompt='changed'),second],ref)

    def test_runtime_coverage(self):
        sizes={k:dict(safetensors=dict(sha256=sha)) for k,sha in
               [('bf16','a'),('original','b'),('matched','c'),('strongest','c')]}
        sizes['Q2_K']=dict(safetensors=None)
        cases=roster(sizes)
        self.assertEqual(len(cases),9)
        self.assertEqual(cases['ggml','Q2_K'],'conventional')
        self.assertEqual(cases['decoded','matched'],'decoded')
        self.assertNotIn(('decoded','bf16'),cases)
        self.assertNotIn(('torch','strongest'),cases)

