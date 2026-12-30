from unittest import TestCase
from unittest.mock import patch
from scripts import locked

class Campaign(TestCase):
    def test_attention(self):
        for phase in locked.PHASES:
            self.assertEqual(locked.attention(phase),'1' if phase in ('deployed','timing') else '0')
        with self.assertRaises(ValueError):locked.attention('unlisted')

    def test_schedule(self):
        plan=[(phase,gpus,args) for phase in locked.PHASES for gpus,args in locked.plan(phase)]
        self.assertEqual(len(plan),37)
        self.assertIn(('tables',(),('scripts.deployment_tables','--verify')),plan)
        self.assertEqual(next(locked.plan('judge')),(('1',),('scripts.temperatures','card2','scripts.judge_probe')))
        for stage in ['quality','core','chat','deployed','judge','rewrite_review']:
            jobs=[(d,c) for p,d,c in plan if c[:2]==('evaluation.campaign',stage)]
            self.assertEqual(len(jobs),2)
            self.assertEqual(jobs[1][1][-1],'--verify')
            self.assertEqual(jobs[0][0],('1',) if stage in ('judge','rewrite_review') else ('0','1'))
        self.assertFalse(any('publish' in task[0] for _,_,task in plan))
        self.assertEqual([task[1] for kind,_,task in plan if kind=='intervals'],list(locked.KEYS))
    def test_plan_is_read_only(self):
        with patch('scripts.locked.subprocess.Popen') as popen,patch('builtins.print') as listing:
            locked.run(locked.PHASES,False)
            self.assertEqual(listing.call_count,37)
            popen.assert_not_called()
