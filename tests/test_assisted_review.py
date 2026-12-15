import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from guard.inventory import Review
from guard.photo_count import scan
from guard.recording import Recording, deficit_starts, metrics, timestamp
from guard.video_ui import analytics_html, inventory_html


class AssistedReviewTests(unittest.TestCase):
    def test_photo_class_counts_and_relative_boxes(self):
        ok, data = cv2.imencode(".jpg", np.zeros((100,200,3), np.uint8))
        self.assertTrue(ok)
        with patch("guard.photo_count.proposals", return_value=[
            [3,.91,20,10,120,90], [3,.8,100,10,190,90], [0,.85,0,0,20,30]
        ]):
            result = scan(dict(id="example",jpeg=base64.b64encode(data)))
        self.assertEqual(result["id"], "example")
        self.assertEqual(result["counts"][:4], [1,0,0,2])
        self.assertEqual(result["boxes"][0][2:], [.1,.1,.6,.9])

    def test_repeated_deficits_and_extra_items(self):
        changes = [(10,"Removed",2),(20,"Returned",1),(30,"Returned",1),
                   (40,"Extra",1),(50,"Removed",1),(61,"Removed",1)]
        review = Review(initial={"bowl":2},current={"bowl":1})
        for frame,action,n in changes:
            review.history.append(dict(frame=frame,instrument="bowl",event=action,quantity=n))
        self.assertEqual(metrics(review), (4,2,1,0))
        self.assertEqual(deficit_starts(review), {"bowl":61})
        self.assertEqual(timestamp(61,30), "00:02.0")
        self.assertIn("Short since 00:02.0", inventory_html(review,[],True,30))
        self.assertIn("Missing now<b>1", analytics_html(review,61,30,120,True))
        self.assertIn("Frame 61", analytics_html(review,61,None,0,True))

    def test_mp4_preserves_frame_count_and_cleans_up(self):
        output = Recording(25,3)
        try:
            for i in range(1,4):
                output.write(np.zeros((90,160,3),np.uint8),[],Review(),i)
            output.finish()
            cap = cv2.VideoCapture(str(output.path))
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),25)
                self.assertEqual([cap.read()[0] for _ in range(4)], [True,True,True,False])
            finally:
                cap.release()
        finally:
            output.discard()
        self.assertFalse(output.path.exists())
