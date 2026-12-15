import unittest
from unittest.mock import patch
from guard.inventory import Accountability
from guard.video_ui import alert_html, inventory_html

ROI = (.055, .055, .94, .95)


def tool(i=1, name="scissors", state="seen"):
    return dict(track=i,label=name,state=state)


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.engine = Accountability(10)
        self.n = 0

    def run_frames(self, n, *tools):
        for _ in range(n):
            self.n += 1
            r = self.engine.update(self.n,list(tools))
        return r

    def test_start_and_reconcile(self):
        self.assertFalse(self.run_frames(35).initial)
        a = tool()
        b = tool(2,"bowl")
        r = self.run_frames(12,a,b)
        self.assertEqual(sum(r.initial.values()), 2)
        self.assertFalse(self.run_frames(12,a,tool(2,"bowl","held")).history)
        self.assertFalse(self.run_frames(15,a,tool(5,"bowl")).history)
        r = self.run_frames(5,a)
        self.assertTrue(r.pending)
        self.assertNotIn("estimates match", alert_html(r,False))
        r = self.run_frames(10,a)
        self.assertEqual(r.differences,{"bowl":-1})
        self.assertIn("1 missing",alert_html(r,True))
        r = self.run_frames(12,a,tool(6,"bowl"))
        self.assertFalse(r.differences)
        self.assertEqual([e["event"] for e in r.history],["Removed","Returned"])
        self.assertIn("Final estimates match",alert_html(r,False))

    def test_same_total_different_classes(self):
        self.run_frames(35,tool())
        r = self.run_frames(12,tool(3,"bowl"))
        self.assertEqual(r.differences,{"scissors":-1,"bowl":1})
        self.assertIn("Final discrepancy",alert_html(r,False))

    def test_class_switch_or_camera_loss(self):
        self.run_frames(35,tool(),tool(2),tool(3))
        r = self.run_frames(15,tool(1,"bowl"),tool(2),tool(3))
        self.assertEqual(r.conflicts,1)
        self.assertFalse(r.history)
        r = self.run_frames(30)
        self.assertTrue(r.warning)
        self.assertFalse(r.history)
        self.assertEqual(sum(r.current.values()),3)

    def test_camera_and_file(self):
        import numpy as np
        from guard.session import Video
        # Test both capture routes without accessing the user's camera.
        for source in [0,"recording.mp4"]:
            with patch("cv2.VideoCapture") as capture, patch("ultralytics.YOLO") as model, \
                    patch("guard.session.observations") as detect:
                from guard.data import NAMES
                model.return_value.names = dict(enumerate(NAMES))
                cam = capture.return_value
                cam.get.return_value = 10.
                cam.read.side_effect = lambda: (True,np.zeros((240,320,3),np.uint8))
                video = Video(source,"fixture.pt")
                capture.assert_called_once_with(source)
                box = dict(track=4,label="scissors",confidence=.93,xyxy=[85,30,135,175])
                detect.return_value = [box]
                for _ in range(40):
                    _,tracks,r = video.read(ROI)
                self.assertEqual(r.initial["scissors"],1)
                self.assertIn("#1",inventory_html(r,tracks,True))
                detect.return_value = [dict(box,xyxy=[0,30,12,175])]
                for _ in range(12):
                    _,tracks,r = video.read(ROI)
                self.assertTrue(r.held)
                self.assertFalse(r.history)
                for _ in range(16):
                    _,tracks,r = video.read(ROI)
                self.assertEqual(r.differences,{"scissors":-1})
                detect.return_value = [dict(box,track=58)]
                for _ in range(25):
                    _,tracks,r = video.read(ROI)
                self.assertEqual([e["event"] for e in r.history],["Removed","Returned"])
                video.close()
                cam.release.assert_called_once()

    def test_dashboard_alert_and_downloads(self):
        import numpy as np
        from streamlit.testing.v1 import AppTest
        self.run_frames(35, tool())
        review = self.run_frames(12)
        with patch("guard.session.Video") as video:
            app = AppTest.from_file("../app.py",default_timeout=30).run()
            if not any(s.label=="Detector" for s in app.selectbox):
                self.skipTest("No local model installed")
            app.button_group[0].set_value("Local webcam").run()
            video.return_value.read.return_value = (np.zeros((120,180,3),np.uint8),[],review)
            video.return_value.index = self.n
            next(b for b in app.button if b.label=="Start").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("1 missing" in m.value for m in app.markdown))
            next(b for b in app.button if b.label=="Stop").click().run()
            self.assertTrue(any("Final discrepancy" in m.value for m in app.markdown))
            self.assertEqual(len(app.get("download_button")),2)
            video.return_value.close.assert_called_once()
