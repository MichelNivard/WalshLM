import errno,unittest
from unittest.mock import patch
from scripts.temperatures import ready

class Monitoring(unittest.TestCase):
    def test_suspended(self):
        for card,device in [('card1','0'),('card2','1')]:
            values=dict(temp1=(51,100))
            with patch('scripts.temperatures.readings',side_effect=[OSError(errno.EBUSY,'busy'),values]),patch(
                'pathlib.Path.read_text',return_value='suspended'),patch('pathlib.Path.exists',return_value=False),patch(
                'subprocess.run') as start:
                self.assertEqual(ready(card),values)
                self.assertTrue(start.call_args.kwargs['check'])
                self.assertEqual(start.call_args.kwargs['env']['ROCR_VISIBLE_DEVICES'],device)
    def test_fail_closed(self):
        for num,state in [(errno.EBUSY,'active'),(errno.EPERM,'suspended')]:
            with patch('scripts.temperatures.readings',side_effect=OSError(num,'error')),patch(
                'pathlib.Path.read_text',return_value=state),patch('subprocess.run') as start:
                with self.assertRaises(OSError):ready('card1')
                start.assert_not_called()
