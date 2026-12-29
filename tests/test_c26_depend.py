import unittest
import numpy as np
from experiments.E4_67C26_update.depend import match, summarize


class Matched(unittest.TestCase):
    def test_equal_step(self):
        delta = np.diag([5., 1., 2., 3., 0.])
        available = np.array([True, False, False, True, True])
        slots = np.array([0, 0, 0, 1, 1])
        a = dict(match(delta, available, np.zeros((5, 4)), slots))
        u, left, right = a[0]
        self.assertEqual(u, 2)
        self.assertEqual(left*5, right*2)
        self.assertEqual(a[3], 'no_control')
        self.assertEqual(a[4], 'unchanged')

    def test_positive_and_silent(self):
        e = [(0, 0, 0, 1, i, 3, 1., 1., []) for i in (0, 1)]
        z = [[1., .1, .5], [1., .8, .1]]
        report = summarize(e, z, np.array([[[3, 1, 0, 2]]]), np.array([[1.]]))
        self.assertEqual(report['nominated']['mean'], .8)
        self.assertEqual(report['all']['n'], 1)
        self.assertAlmostEqual(report['all']['mean'], .45)
