import unittest
import numpy as np

from experiments.E4_60_dual.verify import angle, surfaces, protocol, witness


class Geometry(unittest.TestCase):
    def test_angle(self):
        c = np.zeros(2)
        self.assertAlmostEqual(angle(c, np.array([2., 0., 1.]), np.array([0., 1., 1.])), 90.)
        self.assertAlmostEqual(angle(c, np.ones(3), np.ones(3)), 0.)

    def test_masks_and_priority(self):
        g = np.zeros((300, 8))
        g[51, 1:3] = (1., -.1)
        self.assertEqual(surfaces(g, 0), (-1, None))
        g[120, 1:3] = (1., .05)
        self.assertEqual(surfaces(g, 0), (120, .05))
        row = dict(direct=51, J_alt=164, R_alt=142, L_alt=212, W_alt=153, X_alt=157)
        protocol(row, surfaces(g, 0), (-1, None))
        self.assertEqual(row["VL_alt"], 212)
        g[148, 1:3] = (1., -.01)
        protocol(row, surfaces(g, 0), (-1, None))
        self.assertEqual(row["VL_alt"], 148)

    def test_ray(self):
        d = np.ones((13, 60, 80))
        p = np.broadcast_to(np.eye(4), (13, 4, 4))
        path = np.array([[0., 0., 0.], [1., 0., 0.]])
        t, _, _, gap = witness(d, p, path, 255)
        self.assertEqual(t, 9)
        self.assertGreater(gap, 0.)
