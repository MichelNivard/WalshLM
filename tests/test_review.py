"""Verify the reviewer cannot see model identifiers or generate unchecked evidence."""
import json,unittest
from evaluation import rewrite_review as r

class Review(unittest.TestCase):
    def test_blind(self):
        data={'rewrite':[(i,'style',[],dict(source='a',comment='b',target='c')) for i in range(32)]}
        controls={key:{str(i):['proposal '+str(i)] for i in range(32)} for key in ['hidden1','hidden2']}
        order,items,mapping,fixtures=r.sample(data,dict(audit_sample=list(range(32))),controls)
        self.assertEqual(len(fixtures),4)
        self.assertEqual(len(order),36)
        for i in range(32):
            self.assertEqual(mapping['hidden1',i],mapping['hidden2',i])
            question=r.messages(items[mapping['hidden1',i]])
            self.assertNotIn('hidden',str(question))
            self.assertEqual(len(question),2)
    def test_require_grounded_quotes(self):
        entry=dict(omission=True,addition=True,missing_quote='red',added_quote='blue')
        def check(**kw):
            return r.parse(json.dumps(dict(entry,**kw)),'a red cart','the blue wagon')['valid']
        self.assertTrue(check())
        self.assertFalse(check(missing_quote='blue'))
        self.assertFalse(check(added_quote='red'))
        self.assertFalse(check(added_quote=''))
        self.assertFalse(check(addition=1))
        self.assertFalse(check(omission=False))
        self.assertTrue(check(omission=False,missing_quote=''))
