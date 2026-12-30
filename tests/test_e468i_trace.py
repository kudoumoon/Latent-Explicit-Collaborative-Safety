import unittest
import numpy as np
from experiments.E4_68I_convergence.trace import capsule_sq, scan, G


class SweepTrace(unittest.TestCase):
    def test_straight(self):
        pts = np.array([[-.2, 0, 1], [.5, .198, 1], [1, 0, 1.5], [1.2, 0, 1]])
        np.testing.assert_allclose(capsule_sq(pts, np.array([1., 0.])),
                                   [.04, .198**2, .04, .04])
        self.assertAlmostEqual(capsule_sq(pts, np.zeros(2))[-1], 1.44)

    def test_no_measurement_and_active(self):
        points = np.array([[.4, 0, 1], [.6, 0, 1], [.3, 0, 1], [.3, .2, 1]])
        data = scan(np.array([[0., 1., 1., 1.]]), np.array([[0, 7, 4, 4]]), 7,
                    np.eye(4), points @ G, np.zeros(2), np.array([[1., 0.]]),
                    [np.array([0])], 0)
        self.assertEqual(data, [[2, 1, 0, 1]])
