import unittest
import numpy as np
from experiments.E4_69_system.trails import knots


class TestTrails(unittest.TestCase):
    def test_mirror(self):
        x = np.array([[1.,0.,2.]])
        d = np.zeros((3,1,3))
        d[:,0,0] = [4,2,1]
        self.assertEqual(knots(x,d)[:,0,0].tolist(),[1,0,-1,-3])
