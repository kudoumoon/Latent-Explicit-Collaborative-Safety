import unittest
import numpy as np
from experiments.E4_66C_hy.calibration import calibrate, path_cv


class Calibration(unittest.TestCase):
    def test_ue(self):
        k, edge, px = calibrate([[640,0,639.5],[0,640,359.5],[0,0,1]],1280,720)
        self.assertAlmostEqual(px[0,2],416.5)
        self.assertAlmostEqual(edge[0,2],-10.)
        self.assertAlmostEqual(k[0,2],.5)
        self.assertAlmostEqual(k[0,0],426.5/832)

    def test_time_and_axes(self):
        for n in (13,29,45):
            p = np.tile(np.eye(4),(n,1,1))
            p[0,:3,3] = [-1,0,2]
            x = path_cv(p,np.arange(n)/24)
            self.assertEqual(len(x),1+(n-1)//4)
            np.testing.assert_allclose(x[-1,:3,3],[.4,0,-.8])
            with self.assertRaises(ValueError):
                path_cv(p,np.arange(n)/12)
