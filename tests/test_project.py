import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from guard.collect_runs import ARCHIVES, locate
from guard.inventory import Review
from guard.video_ui import alert_html


class ProjectTests(unittest.TestCase):
    def test_archive_migration_and_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ARCHIVES).mkdir(parents=True)
            old = root / "job.zip"
            new = root / ARCHIVES / "job.zip"
            self.assertEqual(locate(old.name, root), new)
            old.write_bytes(b"archive")
            self.assertEqual(locate(old.name, root), old)
            new.write_bytes(old.read_bytes())
            self.assertEqual(locate(old.name, root), new)
            old.write_bytes(b"different")
            with self.assertRaises(ValueError):
                locate(old.name, root)

    def test_incomplete_review_never_says_final(self):
        for current in [0, 1]:
            review = Review(initial={"bowl": 1}, current={"bowl": current})
            html = alert_html(review, False, True)
            self.assertIn("Incomplete", html)
            self.assertNotIn("Final", html)
            if not current:
                self.assertIn("1 missing", html)

    def test_stopped_and_truncated_uploads(self):
        import numpy as np
        from streamlit.testing.v1 import AppTest
        from guard.data import NAMES

        for action in ("stop", "early_eof", "normal_eof"):
            with self.subTest(action=action), patch("guard.session.Video") as video, patch("cv2.VideoCapture") as capture:
                capture.return_value.read.return_value = (True, np.zeros((100,100,3), np.uint8))
                capture.return_value.get.return_value = 1
                app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
                if not any(s.label == "Detector" for s in app.selectbox):
                    self.skipTest("Requires an installed detector")
                source = video.return_value
                source.webcam = False
                source.fps = 30.
                source.index = 1
                source.frame_count = 1 if action == "normal_eof" else 10
                counts = dict.fromkeys(NAMES, 1)
                review = Review(initial=counts, current=counts.copy(), baseline_frame=1)
                source.read.side_effect = [(np.zeros((100,100,3), np.uint8), [], review), None]
                app.file_uploader[0].upload("clip.mp4", b"fixture", "video/mp4").run()
                next(b for b in app.button if b.label == "Start").click().run()
                if action == "stop":
                    next(b for b in app.button if b.label == "Stop").click().run()
                else:
                    app.run()
                self.assertFalse(app.exception)
                expected = "Final estimates match" if action == "normal_eof" else "Incomplete review"
                self.assertTrue(any(expected in m.value for m in app.markdown))
                self.assertEqual(bool(app.error), action == "early_eof")
                self.assertNotIn("export_problem", app.session_state)
                self.assertTrue(app.session_state["recording"].path.is_file())
                label = "Download annotated MP4" if action == "normal_eof" else "Download partial MP4"
                self.assertIn(label, [b.label for b in app.get("download_button")])
                source.close.assert_called_once()
