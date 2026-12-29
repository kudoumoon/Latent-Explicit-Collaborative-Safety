import unittest
import numpy as np

from experiments.E4_67C13_applicability.effects import contrasts, clocks


class TestEffects(unittest.TestCase):
    def test_offsetting_effects(self):
        z, p, b = np.zeros((3, 90, 34))
        z[0, 0], p[0, 0], b[0, 0] = 1., 2., .1
        r = contrasts(z, p, b, np.array([[0, 1]]))
        self.assertEqual(r['common']['loss'], 1)
        self.assertEqual(r['direct']['gain'], 1)
        self.assertEqual(r['opposed'], 1)
        self.assertEqual(r['full']['both'], 1)

    def test_no_early(self):
        v = np.zeros((2, 2, 2))
        v[:, 1] = 1.
        r = clocks(v, [np.zeros(2, bool), np.ones(2, bool)], np.array([0, 3]), np.arange(2))
        self.assertEqual(r['early'], {'n': 0})
        self.assertEqual(r['late']['signs']['plus'], 2)
