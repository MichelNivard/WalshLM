import os, unittest
import torch,numpy as np
from walshlm import fit,codec as c

class Fit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.device=os.environ.get('WALSH_TEST_DEVICE','cpu')
        self.tab=fit.table(self.device)
    def test_quadratic(self):
        x=torch.randn(128,96,device=self.device)
        w=torch.randn(7,96,device=self.device)
        base=torch.randn(128,7,device=self.device)
        goal=torch.randn(128,7,device=self.device)
        importance=torch.rand(128,device=self.device)
        h,g=fit.moments(x,w,goal,base,importance,None,1e-5,0.)
        delta=torch.zeros_like(w)
        delta[:,32:64]=torch.randn_like(delta[:,32:64])
        diff=((2*g+delta@h)*delta).sum()
        def cost(y): return ((base+x@y.T-goal).square()*importance[:,None]).sum()/importance.sum()
        torch.testing.assert_close(diff,cost(w+delta)-cost(w),rtol=2e-5,atol=1.e-4)
    def test_accepted(self):
        w=torch.randn((28,96),device=self.device).bfloat16()
        x=torch.randn(132,96,device=self.device).bfloat16()
        importance=torch.rand(len(x),device=self.device)
        goal=x@w.T
        gamma=torch.randn(28,device=self.device).bfloat16()
        choices=torch.randint(0,65536,(84,32),device=self.device)
        for mode in ['nv','w2','w4','pair']:
            p=fit.initialize(w,mode,choices,self.tab)
            if mode=='nv':self.assertEqual(p.bytes(),c.encode(mode,w.cpu().float().numpy()))
            for mix in (0.,.5,1.):
                out,stats=fit.optimize(w,p,choices,x,goal,None,importance,self.tab,gamma,mix=mix)
                self.assertLessEqual(stats[2].item(),stats[0].item()+1.e-5)
                exact=torch.from_numpy(c.decode(mode,out.bytes(),w.shape)).float().bfloat16()
                torch.testing.assert_close(out.weight.cpu(),exact,atol=1e-10,rtol=0.)
    def test_ties(self):
        x=torch.tensor([0.,.25,.75,1.25,1.75,2.5,3.5,5.,6.,-.25,-1.,-3.,-4.,-5.,-6.,36.],device=self.device)[None,:]
        y,q=fit.candidate(x,torch.tensor([[56]],device=self.device),1.,'nv',self.tab)
        self.assertEqual(self.tab['f8'][56],1.)
        np.testing.assert_array_equal(q.cpu().numpy().reshape(1,-1),c.nv_codes(x.cpu().numpy(),1.,[56])[1])

if __name__=='__main__':unittest.main()
