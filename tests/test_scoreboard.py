from unittest import TestCase
from scripts import scoreboard as s
from scripts import token_audit as audit

class Scores(TestCase):
    def test_control_map(self):
        lock=s.read(s.LOCK)
        for key in s.KEYS:
            decision=s.read(s.DATA/'choices'/(key+'.json'))
            names=s.order(decision)
            self.assertEqual(names[:3],['bf16','original','matched'])
            self.assertCountEqual(names,lock['boards'][key]['methods'])
            for k,x in decision['methods'].items():
                if x['match']:self.assertLess(names.index(x['match']),names.index(k))

    def test_source_counts(self):
        items=[dict(domain='a',origin='a'*64,source='b',index=0,diagnostics=dict(
            sampled=1,kl_sum=0.,high_margin_flips=0),length=10,metrics={'primary':[9,3.,9,4]})]
        expected={'a':(1,10,9,dict(b=1))}
        audit.membership(items,expected)
        for wrong in [dict(origin='unhashed'),dict(text='accidental'),dict(source='a'),
                      dict(domain='a1'),dict(length=9),dict(metrics={'primary':[8,3.,8,4]})]:
            with self.assertRaises(ValueError):audit.membership([dict(items[0],**wrong)],expected)

    def test_test_set_sizes(self):
        for key in s.KEYS:
            splits=audit.description(key,'main')
            self.assertEqual(len(splits),2)
            quota=250000 if key.endswith('Instruct') else 1000000
            self.assertGreaterEqual(sum(v[2] for v in splits.values()),quota)
            self.assertTrue(all(n==sum(b.values()) for n,_,_,b in splits.values()))
            if key.endswith('Instruct'):
                self.assertEqual(audit.description(key,'prose'),audit.description(key.removesuffix('-Instruct'),'main'))
