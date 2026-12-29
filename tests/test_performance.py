import unittest,math
from scripts.performance import ratios,observed
from runtime.traces import digest,worker
from runtime.benchmark import aggregate

def fixture(method,name,natural=False):
    speed=200 if name=='ggml' else 100
    base=method=='bf16'
    return dict(runtime=name,method=method,backend='conventional' if method.startswith('Q') else 'hip',
                prefill_tps=speed*4,decode_tps=speed,aggregate_tps=speed,total_incremental_bytes=100 if base else 50,
                natural=natural)

class Cost(unittest.TestCase):
    def group(self,stop=False):
        return [fixture(k,name,stop) for name in ('ggml','torch') for k in ('bf16','original','matched','4.5','3','2.5')]+[fixture('Q4_K_M','ggml',stop)]
    def test_matched(self):
        for row in ratios(self.group()):
            self.assertEqual(row['same_backend_decode_vs_bf16'],1)
            self.assertEqual(row['aggregate_vs_Q4_K_M'],row['aggregate_vs_fastest_bf16'])
            self.assertEqual(row['same_backend_incremental_bytes_vs_bf16'],1 if row['method']=='bf16' else .5)
        for row in ratios(self.group(True)):self.assertIsNone(row['aggregate_vs_fastest_bf16'])
        with self.assertRaises(ValueError):ratios([r for r in self.group() if r['method']!='original'])
    def test_join(self):
        item=dict(batch=1,prompt=9,start=80,end=3000010,generated=2,input_sha256='a',output_sha256='b',
            step_ms=[.1],seconds=.0011,first_ms=1,prefill_tps=9000,decode_tps=10000,stopped=True,
            allocated=[dict(peak=98)])
        w=dict(load_time=.5,all_memory={'peak_rss':900},before={},loaded={},measured=[item]*7,warmup=[item]*2)
        case=dict(runtime='torch',topology='single',batch=1,label='bf16',backend='bf16',length=32,natural=True,artifact='x')
        spec=dict(**case,code={},bytes=100,manifest='r',attention='sdpa-aotriton-enabled')
        trace=dict(spec=spec,workers=[worker(w)])
        row=dict(**case,id=digest(spec),input_sha256='a',measurements=[dict(devices={'card1':
            {'vram':{'max':1000},'incremental_peak':120}})],summary=aggregate([w]))
        quality=dict(n=2,correct=1,matches=2,nll=1.,perplexity=math.e,agreement_pct=100.,accuracy_pct=50.)
        q=dict(spec=dict(case=dict(case,key='k',manifest='r',attention=spec['attention']),shared=dict(freeze='r'),implementation={}),
               summary=dict(metrics=dict(primary=quality)))
        joined=observed('k',row,trace,q,'r')
        self.assertEqual(joined['prompt_tokens'],9)
        self.assertEqual(joined['total_incremental_bytes'],120)
        self.assertEqual(joined['eos_stops'],7)
        with self.assertRaises(ValueError):observed('k',row,trace,q,'wrong')
        self.assertEqual(joined['attention'],spec['attention'])
        q['spec']['case']['attention']='math'
        with self.assertRaisesRegex(ValueError,'attention policy'):observed('k',row,trace,q,'r')
