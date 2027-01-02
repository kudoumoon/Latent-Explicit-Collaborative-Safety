import unittest
import numpy as np
from experiments.E4_69_system import dispatch as d


class Split(unittest.TestCase):
    def test_independent_pixels_survive(self):
        a = (np.array([.1,.4]),np.array([11,12]))
        b = (np.array([.2,.3]),np.array([42,43]))
        z,p = d.join(a,b)
        self.assertEqual(z.tolist(),[.1,.3])
        self.assertEqual(p.tolist(),[11,43])

    def test_unknown_and_charged(self):
        row = dict(label='BLOCK',signal=None,timely=False,early=False,split=True,
                   expired=True,calls=2,paid=64,trace=[dict(over_frame=True,ms=50.)])
        s = d.stats([row])
        self.assertEqual((s['alarms'],s['expired'],s['columns']),(0,1,64))
