import unittest
from guard.data import NAMES
from guard.video_audit import score, replay


class VideoAuditTest(unittest.TestCase):
    def test_missed_substitution_and_false_alarm(self):
        a = dict.fromkeys(NAMES, 0)
        b = a.copy()
        a[NAMES[0]] = b[NAMES[1]] = 1
        same = dict(initial=a, final=a)
        swap = dict(initial=a, final=b)
        s = score({'1':same, '2':swap}, {'1':swap, '2':same})
        self.assertEqual((s['recall'], s['false_alarms'], s['exact_final']), (0,1,0))
        self.assertIsNone(score({'1':same}, {'1':same})['recall'])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            score({'1':{}}, {'1':{'initial':dict.fromkeys(NAMES)}})
        with self.assertRaises(ValueError):
            replay(['{"frame": 1, "items": []}'], 10)
