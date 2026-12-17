import unittest

import numpy as np

from experiments.E4_19_frustum import audit


class TestFrustum(unittest.TestCase):
    def setUp(self):
        self.pose = np.eye(4)
        self.k = np.array([[40., 0., 39.5], [0., 40., 29.5], [0., 0., 1.]])

    def test_crossing(self):
        points = np.array([[.5, 0., -.1], [.5, .2, -.1], [.5, 0., .1]])
        stat = audit.measure(np.array([[0., 0., 0.], [1., 0., 0.]]),
                             self.pose, self.k, points, np.array([7, 8, 52]))
        self.assertEqual((stat['in_band'], stat['along'], stat['interior_only']), (1, 1, 1))
        self.assertEqual(audit.classify(stat), 'may_enter')

    def test_inverted_pose(self):
        self.pose[0, 0] += 1.e-6
        points = np.array([[1.+1.e-6, .75, -1.], [0., -.751, -1.]])
        values = audit.plane_values(points, np.zeros(3), self.pose, self.k)
        self.assertAlmostEqual(values[0, 2], 0.)
        self.assertAlmostEqual(values[0, 3], 0.)
        self.assertLess(values[1, 4], 0.)
        self.assertEqual(audit.clip(values, values)[2].tolist(), [True, False])

    def test_band(self):
        path = np.array([[0., 0., 0.], [.9, 0., 0.]])
        for v, label in [(7, 'outside_expanded_only'), (51, 'outside_supported'), (52, 'outside_expanded_only')]:
            stats = audit.measure(path, self.pose, self.k, np.array([[0., 0., .1]]), np.array([v]))
            self.assertEqual(audit.classify(stats), label)

    def test_invalid(self):
        a = np.ones((1, 5))
        with self.assertRaises(ValueError):
            audit.clip(a, a*np.nan)
