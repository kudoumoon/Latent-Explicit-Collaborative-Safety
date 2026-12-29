import unittest

import numpy as np
from experiments.E4_67C14_relations import bounds as b


class BoundsTest(unittest.TestCase):
    def test_three_distances_and_guard(self):
        p = np.array([[0., 0., 1.]])
        a = np.zeros((4, 121, 2))
        a[:, :, 0] = np.array([.18, .199, .21, .209])[:, None]
        v = b.interval(p, np.array([.01]), a, np.array([[True], [False], [False], [False]]))
        s = b.categories(v)
        np.testing.assert_array_equal(s['certified'], [True, False, False, False])
        np.testing.assert_array_equal(s['excluded'], [False, False, True, False])
        np.testing.assert_array_equal(s['unresolved'], [False, True, False, True])

    def test_all_points_and_endcap(self):
        p = np.array([[0., 0., 1.5], [.25, 0., 1.]])
        a = np.zeros((1, 121, 2))
        v = b.interval(p, np.array([.009, 0.]), a, np.zeros((1, 2), bool))
        np.testing.assert_allclose(v, [[.191, .209]])
        self.assertTrue(b.categories(v)['unresolved'][0])

    def test_empty(self):
        v = b.interval(np.zeros((0, 3)), np.empty(0), np.zeros((1, 121, 2)),
                       np.zeros((1, 0), bool))
        self.assertTrue(b.categories(v)['unavailable'][0])
