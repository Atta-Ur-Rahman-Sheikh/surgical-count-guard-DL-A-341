import unittest
from pathlib import Path
from importlib.util import find_spec


@unittest.skipUnless(find_spec("streamlit"), "Install dashboard dependencies")
class DashboardTests(unittest.TestCase):
    def test_unreadable_uploads(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
        app.file_uploader[0].upload("broken.mp4", b"invalid", "video/mp4").run()
        self.assertFalse(app.exception)
        self.assertIn("first frame", app.error[0].value)
        self.assertTrue(next(b for b in app.button if b.label == "Start").disabled)
        app.button_group[0].set_value("Confidence check").run()
        if app.file_uploader:
            app.file_uploader[0].upload("broken.jpg", b"invalid", "image/jpeg").run()
            self.assertFalse(app.exception)
            self.assertIn("JPEG or PNG", app.error[0].value)

    def test_manual_review(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(next(b for b in app.button if b.label == "Start").disabled)
        next(b for b in app.button if b.label == "Check manual counts").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("unresolved" in w.value for w in app.warning))
        next(b for b in app.button if b.label == "Record").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["ledger"]), 1)
        next(b for b in app.button if b.label == "Clear session").click().run()
        self.assertTrue(app.session_state["ledger"])
        next(b for b in app.button if b.label == "Clear everything").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["ledger"])

    @unittest.skipUnless(find_spec("cv2"), "Install OpenCV")
    def test_video_adapter(self):
        import cv2
        import numpy as np
        from tempfile import TemporaryDirectory
        from guard.session import Video

        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"fixture.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((64,64,3), dtype=np.uint8))
            writer.release()
            source = Video(path)
            try:
                frame, tracks, review = source.read((.25,.25,.75,.75), .1)
                self.assertTrue(frame[16,16].any())
                self.assertFalse(tracks)
                self.assertFalse(review.current)
                self.assertIsNone(source.read((.25,.25,.75,.75), .1))
            finally:
                source.close()
            from streamlit.testing.v1 import AppTest
            app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=30).run()
            app.file_uploader[0].upload("fixture.avi", Path(path).read_bytes(), "video/avi").run()
            self.assertTrue(any("Opening frame" in s.value for s in app.caption))
            next(b for b in app.button if b.label == "Start").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["index"], 1)
            temporary = Path(app.session_state["temporary"])
            next(b for b in app.button if b.label == "Stop").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(temporary.exists())
