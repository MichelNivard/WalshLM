from unittest import TestCase
from scripts.campaign_costs import details

class Occupancy(TestCase):
    def setUp(self):
        self.row=dict(job=dict(stage='core',key='model',label='bf16',split=None),alias=None,
             gpu=1,started=400.,ended=415.)

    def test_interruption(self):
        r=details(self.row,[(20.,35.,1,150.),(151.,181.,0,399.)])
        self.assertEqual((r['attempts'],r['prior_s'],r['final_s'],r['total_s']),(3,45.,15.,60.))
        with self.assertRaises(ValueError):details(self.row,[(230.,394.,0,403.)])
        with self.assertRaises(ValueError):details(self.row,[(240.,275.,0,310.),(300.,301.,1,380.)])
        with self.assertRaises(ValueError):details(self.row,[(240.,230.,0,380.)])

    def test_no_interruption(self):
        r=details(self.row,[])
        self.assertEqual(r['total_s'],15.)
        self.assertEqual(r['attempts'],1)

