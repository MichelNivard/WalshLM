import unittest
from runtime.traces import compact,worker,compare,reaggregate
from runtime.benchmark import aggregate
from scripts.costs import span

def fake(start,n,stop):
    t0=12341230
    steps=[] if stop else [3100800,1250078,1900033]
    ms=[s*1.e-6 for s in steps]
    total=t0+sum(steps)
    return dict(prompt=32,batch=1,generated=len(ms)+1,first_ms=t0*1.e-6,prefill_tps=32.e9/t0,
        decode_tps=len(ms)*1000/sum(ms) if ms else None,step_ms=ms,seconds=total*1.e-9,
        stopped=stop,start=start,end=start+total+10000,input_sha256='a',output_sha256=str(n))
class Traces(unittest.TestCase):
    def test_stats(self):
        for stop in (True,False):
            group=[]
            for j in range(2):
                records=[fake(j*17000,i,stop) for i in range(9)]
                group.append(dict(loaded={},all_memory={},before={},load_time=1.+j,measured=records[2:],warmup=records[:2]))
                compare(reaggregate([worker(w) for w in group]),aggregate(group))
    def test_bad_trace(self):
        t=fake(0,0,False)
        t['step_ms'][-1]+=0.2
        with self.assertRaises(ValueError):compact(t)
    def test_union(self):
        self.assertEqual(span([(12,19),(4,6),(5,9),(7,8),(19,20)]),13)
        with self.assertRaises(ValueError):span([(12,11)])
