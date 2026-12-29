from pathlib import Path
import unittest
from scripts.study import PHASES,tasks,command,KEYS
class Study(unittest.TestCase):
    def test_schedule(self):
        plan=[r for p in PHASES for r in tasks(p)]
        for row in plan:
            module=command(row)[2]
            self.assertTrue(Path(module.replace('.','/')+'.py').is_file(),module)
            if module=='walshlm.queue':self.assertTrue(Path(row[-1]).is_file())
            self.assertNotIn('evaluation.campaign',row)
        self.assertEqual(len([r for r in plan if r[0]=='study' and r[1]=='index']),4)
        self.assertEqual({r[1] for r in plan if r[0]=='initial'},set(KEYS))
        phases=[r[0] for r in plan]
        for a,b in [('clean_chat','grid'),('recheck','trajectory'),('trajectory','research'),
                    ('draw_check','short_draws'),('gradient_screen','low_rate'),('anchors','promote'),
                    ('wide_fit','range_report'),('range_report','range_census')]:
            self.assertLess(phases.index(a),phases.index(b))
