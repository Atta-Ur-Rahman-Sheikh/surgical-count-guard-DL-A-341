import unittest
from guard.inventory import Accountability
from guard.recording import event_text
from guard.scene import appearance
import numpy as np


def item(i=1,label="scissors",**extra):
    return dict(track=i,label=label,state="seen",**extra)


class SceneTests(unittest.TestCase):
    def test_setup_placement_is_confirmed_only_once(self):
        e=Accountability(10)
        for f in range(1,41):
            r=e.update(f,[item()]+([item(2,arrival_frame=15)] if f>=15 else []))
        self.assertEqual((r.initial["scissors"],r.current["scissors"]),(1,2))
        self.assertEqual(len(r.history),1)
        self.assertEqual(r.history[0]["frame"],30)
        self.assertIn("first seen",event_text(r.history[0],10))

    def test_dormant_track_retains_family(self):
        e=Accountability(10)
        for f in range(1,31):
            e.update(f,[item(),item(2)])
        e.update(31,[item()])
        for f in range(32,50):
            r=e.update(f,[item(),item(2,"bowl")])
        self.assertFalse(r.history)
        self.assertEqual(r.conflicts,1)

    def test_uncertain_loss_has_bounded_delay(self):
        e=Accountability(10)
        for f in range(1,31):
            e.update(f,[item(),item(2)])
        for f in range(31,47):
            r=e.update(f,[item(partial_ids=[2])])
        self.assertFalse(r.history)
        for f in range(47,53):
            r=e.update(f,[item(partial_ids=[2])])
        self.assertEqual(len(r.history),1)
        self.assertEqual(r.history[0]['event'],'Removed')

    def test_no_override_on_wide_or_empty_crop(self):
        frame=np.zeros((30,50,3),dtype=np.uint8)
        for box in [[0,0,40,20],[0,0,0,0]]:
            self.assertEqual(appearance(frame,box,70,'ring_clamp'),'ring_clamp')

