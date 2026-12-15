import unittest
import numpy as np
from guard.scoring import evaluate, matches, reliability, dominated
from guard.inspect_image import decisions


class StudyTests(unittest.TestCase):
    def test_one_to_one(self):
        r=dict(id='dup',truth=[[2,0,0,5,5]],
               boxes=[[2,.5,0,0,5,5],[2,.9,0,0,5,5],[4,.8,0,0,5,5]])
        self.assertEqual([b[2][0] for b in matches(r)],[True,False,False])
        m=evaluate([r])
        self.assertEqual((m['fp'],m['fn'],m['tp']),(2,0,1))
        self.assertEqual(m['count_mae'],2)
        self.assertEqual(m['exact_class_count'],0)

    def test_missed_and_class_count(self):
        r=dict(id='empty',truth=[[2,0,0,5,5]],boxes=[])
        self.assertEqual(evaluate([r])['fn'],1)
        r['boxes']=[[4,.9,0,0,5,5]]
        m=evaluate([r])
        self.assertEqual(m['exact_class_count'],0)
        self.assertEqual(m['count_mae'],0)

    def test_ece_and_pareto(self):
        self.assertAlmostEqual(reliability(np.array([0.,1.,.5]),np.array([0,1,1]))['ece'],1/6)
        self.assertEqual(dominated({'a':(1,2),'b':(2,3),'c':(3,1)}),{'a':[],'b':['a'],'c':[]})

    def test_still_rejection(self):
        cfg=dict(calibration=dict(slope=1.,intercept=0.),minimum=.1,accept=.8)
        out=list(decisions([[3,.09],[2,.9],[4,.6],[0,.99]],cfg))
        self.assertEqual([r['Decision'] for _,r in out],['Candidate','Not sure','Review class'])
        self.assertIsNone(out[-1][1]['Calibrated'])

    def test_focal(self):
        import torch
        from guard.focal import FocalBCE
        x=torch.zeros(3,requires_grad=True)
        y=FocalBCE()(x,torch.tensor([0.,.5,1.]))
        self.assertEqual(tuple(y.shape),(3,))
        self.assertAlmostEqual(float(y.detach().mean()),np.log(2)/4)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
