import unittest
from pathlib import Path
from guard.data import NAMES
from guard.inventory import Review
from guard.video_reference import align, event_hits


class ReferenceTests(unittest.TestCase):
    def test_iou_one_to_one(self):
        a = [0,0,4,4]
        self.assertEqual(len(align([a,a],[[0,0,2,4]])),1)
        self.assertFalse(align([a],[]))
        self.assertFalse(align([a],[[0,0,1,4]]))

    def test_signed_events(self):
        ref = [(5,'clamp',-1),(6,'clamp',-1)]
        pred = [(4,'clamp',-1),(6,'clamp',1),(8,'clamp',-1)]
        self.assertEqual(event_hits(ref,pred,3),[3])
        self.assertEqual(event_hits(ref,pred,1),[])

    def test_gallery(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path('app.py').resolve()),default_timeout=40).run()
        app.button_group[0].set_value('Demos').run()
        self.assertFalse(app.exception)
        for key in ['1','2','3','4','5']:
            if key=='4' and not Path('artifacts/demos/cim.mp4').exists():
                break
            app.selectbox[0].set_value(key).run()
            self.assertFalse(app.exception)
            if key in ('1','2','3'):
                self.assertEqual(len(app.dataframe[-1].value),len(NAMES))

    def test_review_export(self):
        from streamlit.testing.v1 import AppTest
        if not list(Path('artifacts/models').glob('*.pt')):
            self.skipTest('Requires model files')
        app = AppTest.from_file(str(Path('app.py').resolve()),default_timeout=40).run()
        first = dict.fromkeys(NAMES,1)
        app.session_state['review'] = Review(initial=first,current=dict(first,bowl=0),baseline_frame=90)
        app.session_state['index'] = 150
        app.run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label=='Confirm review').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('1 missing' in e.value for e in app.error))
        self.assertTrue(any(b.label=='Download reviewed counts' for b in app.get('download_button')))

