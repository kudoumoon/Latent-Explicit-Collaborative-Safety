import unittest
import numpy as np

from experiments.E4_68F_relations.closest import add, calibrate


class Closest(unittest.TestCase):
    def test_shift_does_not_explain_history_effect(self):
        p = np.array([[.7, .8], [.2, .65]])
        g = np.array([[.3, -2.], [.3, -2.]])
        x, z = add(p, g)
        np.testing.assert_allclose(np.diff(x, axis=0), np.diff(z, axis=0))
        b0, b1 = calibrate(np.array([0, 1, 2, 3]), np.array([False, False, True, True]))
        self.assertGreater(b1, 0.)
        self.assertAlmostEqual(b0 + 1.5*b1, 0.)
