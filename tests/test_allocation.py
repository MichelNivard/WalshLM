import itertools,unittest,tempfile
from pathlib import Path
import numpy as np
from walshlm import allocation as a,codec

class TestAllocation(unittest.TestCase):
    def test_exact(self):
        names=list('abcde')
        rng=np.random.default_rng(42)
        lengths=dict(zip(names,(1,1,2,3,5)))
        costs={k:{m:4+lengths[k]*codec.BLOCK_BYTES[m] for m in a.MODES} for k in names}
        values={k:{m:float(rng.normal()) for m in a.MODES} for k in names}
        for cap in (145,146,153,169,200,241):
            possible=[]
            for modes in itertools.product(a.MODES,repeat=5):
                if sum(costs[k][m]+1 for k,m in zip(names,modes))<=cap:
                    possible.append(sum(values[k][m] for k,m in zip(names,modes)))
            ans,n,v=a.optimize(costs,values,cap)
            self.assertAlmostEqual(v,min(possible))
            self.assertLessEqual(n,cap)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'mix'
                self.assertEqual(a.write(p,ans,lambda k,m:bytes(costs[k][m])),n)
                self.assertEqual({k:m for k,m,b in a.parse(p,{k:(lengths[k],32) for k in names})},ans)
        with self.assertRaises(ValueError):a.optimize(costs,values,144)
