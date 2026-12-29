import unittest
from unittest.mock import patch
from scripts.replay_choice import timings,summary
from scripts.candidates import signature

class TestChoiceReplay(unittest.TestCase):
    def test_require_matched_workload(self):
        key='SmolLM2-135M'
        panel={'release_runs':{'x':'run'}}
        row=dict(label='x',runtime='torch',backend='triton',batch=1,length=512,topology='single',
            natural=False,id='timing',artifact='digest',summary=dict(step_ms={'median':5.},repeats=7,decode_tps={}))
        data=dict(key=key,scope='development',rows=[row])
        with patch('scripts.replay_choice.read',return_value=data):
            self.assertEqual(timings(key,panel)['x']['run'],'run')
            for edit in ({'length':2048},{'batch':4},{'backend':'bf16'},{'natural':True}):
                data['rows']=[dict(row,**edit)]
                with self.assertRaises(ValueError):timings(key,panel)
            data['rows']=[row,row]
            with self.assertRaises(ValueError):timings(key,panel)
            data['rows']=[]
            with self.assertRaises(ValueError):timings(key,panel)

    def test_average_by_draw(self):
        info=dict(perplexity=2.,agreement_pct=93.,accuracy_pct=83.)
        scores={str(s):dict(run=str(s),total=dict(info,perplexity=v),matched_total=info)
            for s,v in [(1729,3.),(3253,5.)]}
        board=dict(primary_leader='s',nll_leader='s',frontier=['s'],within_se=['s'])
        method=dict(rate='4.5',signature=signature(dict(mode='w4-wide',keep=128)),
            trials=scores,latency={'median_ms':12.},summary={'primary':dict(mean=.4,sd=.2)})
        choices=dict(seeds=[1729,3253],replicates={'s':method},selection={'4.5':dict(board,dialogue=board)},
            methods={'4.5':{'signature_id':'s'}})
        with patch('scripts.replay_choice.read',return_value={'total':info}):
            row,=summary('SmolLM2-1.7B-Instruct',choices)
            self.assertEqual(row['selection_pool'],'dialogue')
            self.assertEqual(row['perplexity'],4.)
            self.assertAlmostEqual(row['perplexity_sd'],2**.5)
            self.assertEqual(row['matched_perplexity'],2.)
            self.assertEqual(row['original_agreement_pct'],93.)
            self.assertEqual(row['role'],'4.5')

