import unittest

import numpy as np

from experiments.E4_68M_relations import echo_swap as es


class EchoTest(unittest.TestCase):
    def test_same_quota(self):
        h = np.array([0, 0, 0, 2, 2, 3])
        x = np.array([True, True, False, True, True, True])
        ref = np.array([True, False, False, False, True, False])
        self.assertEqual(es.match(h, x, ref, ~x, np.arange(6), h).tolist(), [0, 1, 0, 0, 1, 0])

    def test_tie(self):
        x = np.array([[1., 2., 2., 0.], [2., 3., 0., 1.]])
        win, drop, margin = es.preference(x, np.arange(2), np.array([[1, 0, 0, 1]]*2, bool))
        self.assertEqual(win.tolist(), [0, 1])
        self.assertEqual(drop.tolist(), [0, 1])
        self.assertEqual(margin.tolist(), [1., 1.])

    def test_strata(self):
        sites = np.array([[0, 2], [0, 3], [1, 5]])
        g, n = es.strata(sites, np.array([0, 0, 1, 2]),
                         np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1]], bool))
        self.assertEqual(n[g].tolist(), [2, 2, 1])

    def test_clock_stat(self):
        obs = np.arange(4*18).reshape(4, 1, 18) % 3 - 1
        echo = es.pp.describe(np.stack([obs, obs[..., np.r_[3:-1:-1, 7:3:-1, 17:7:-1]]]),
                              np.zeros((3, 1, 3)), np.zeros((3, 1)),
                              np.zeros((2, 1, 3)), np.zeros((2, 1, 3)))[0]
        np.testing.assert_array_equal(echo[:, 0], echo[:, 1])

    def test_stable_projection(self):
        k = np.array([[384., 0., 317.], [0., 350., 182.], [0., 0., 1.]])
        uv = np.array([[6., 6., 1.], [618., 6., 1.], [18., 354., 1.]])
        x = (uv@np.linalg.inv(k).T)*1.7
        for step in (-np.inf, np.inf):
            grid = es.cell(np.nextafter(x, step), k, np.array([52, 30]), True)
            np.testing.assert_array_equal(grid, [[0, 0], [51, 0], [1, 29]])
        z = np.full((30, 52), 1.7)
        np.testing.assert_array_equal(es.response(x, grid, z), [1, 0, 0])
        z[1, 1] = 0.
        np.testing.assert_array_equal(es.response(x, grid, z), [0, 0, 0])
        x[1, 0] -= 1e-8
        self.assertEqual(es.cell(x, k, np.array([52, 30]), True)[1, 0], 50)
