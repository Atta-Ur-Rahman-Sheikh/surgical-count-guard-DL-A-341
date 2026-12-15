import unittest
from guard.table_tracks import TableTracker


class TableTrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = TableTracker(30)
        self.tool = dict(label="scissors", xyxy=[70,100,125,255], confidence=.9, track=1)

    def step(self,*items):
        return self.tracker.update(items,(480,854))

    def test_dropout_and_id_change(self):
        for _ in range(20):
            observed = self.step(self.tool)
        for _ in range(15):
            held = self.step()
            self.assertEqual(held[0]["state"], "held")
            self.assertIsNone(held[0]["confidence"])
        recovered = self.step(dict(self.tool,track=77,label="ring_clamp"))
        self.assertEqual(recovered[0]["track"],observed[0]["track"])
        self.assertEqual(recovered[0]["label"], "scissors")
        for _ in range(50):
            absent = self.step()
        self.assertEqual(absent,[])

    def test_unconfirmed_and_nested_boxes(self):
        self.assertEqual(self.step(self.tool), [])
        part = dict(self.tool,track=2,xyxy=[75,105,115,160],confidence=.6)
        for _ in range(30):
            tracks = self.step(part,self.tool)
        self.assertEqual(len(tracks),1)
        self.assertEqual(self.step(dict(self.tool,confidence=.19))[0]["state"],"weak")

    def test_adjacent_tools(self):
        other = dict(self.tool,track=2,xyxy=[128,100,180,255])
        for _ in range(25):
            tracks = self.step(self.tool,other)
        self.assertEqual(len({t["track"] for t in tracks}),2)
        self.assertEqual([t["track"] for t in tracks],
                         [t["track"] for t in self.step(other,self.tool)])
