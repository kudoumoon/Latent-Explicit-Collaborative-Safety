import unittest
import numpy as np
from experiments.E4_69_system.bands import position,raster,select


class TestBands(unittest.TestCase):
    def test_interpolate(self):
        x = np.array([0.,6.,12.,24.])
        for t in range(1,18):
            self.assertAlmostEqual(position(x,t),t)

    def test_crop(self):
        xyz = np.array([[20.,10.,1.],[100.,0.,-1.],[0.,-3.,1.]])
        score = raster(xyz,np.eye(3),np.eye(4),np.ones(3))
        self.assertEqual(np.flatnonzero(score).tolist(),list(range(14,26)))
        self.assertAlmostEqual(score.sum(),1.)
        core = list(range(30,62))
        picked = select(core,score)
        self.assertEqual(len(set(picked)),64)
        self.assertEqual(set(picked[32:44]),set(range(14,26)))
