import unittest

import numpy as np

from experiments.E4_67C10_evidence.corridor import (
    COLS, FIELDS, HEIGHT, ROWS, WIDTH, masks, measure, rays, review, targets)
from experiments.E4_67C9_motion.geometry import _anchors


class TestCorridor(unittest.TestCase):
    def setUp(self):
        self.p = np.tile(np.eye(4), (49, 1, 1))
        self.a = np.zeros((34, 3))
        self.a[:, 2] = np.arange(34)/33
        self.k = np.array([[400., 0., 312.], [0., 400., 180.], [0., 0., 1.]])

    def test_blind(self):
        self.p[0, :3, 3] = [1., .3, 0.]
        t = np.arange(49)/24
        b = rays(self.p, self.k, self.a, t)
        self.assertEqual(set(b), {'ticks', 'origin', 'direction', 'actions_m'})
        np.testing.assert_array_equal(b['ticks'], np.arange(0, 48, 4))
        self.assertEqual(b['origin'].shape, (12, ROWS, COLS, 3))
        np.testing.assert_allclose(b['origin'][0, 0, 0], [1., .3, 0.])
        np.testing.assert_allclose(b['direction'][0, 15, 26], [5.5/400, 5.5/400, 1.])
        with self.assertRaises(ValueError):
            rays(self.p, self.k, self.a[::-1], t)

    def test_strict_clamp_and_start(self):
        a = np.array([[0., 0., .5], [0., 0., 0.], [-.5, 0., 0.]])
        x = np.array([0., 0., .196, .194, 0., 0., 0., -.4, 0.])
        y = np.array([0., 0., 0., 0., .496, .494, 0., 0., 0.])
        z = np.array([.205, .206, .3, .3, .3, .3, .696, 0., .694])
        result = np.stack(list(masks(x, y, z, a)))
        self.assertEqual(np.flatnonzero(result[0]).tolist(), [1, 3, 5, 8])
        self.assertFalse(result[1].any())
        self.assertEqual(np.flatnonzero(result[2]).tolist(), [7])
        np.testing.assert_array_equal(result[::-1], np.stack(list(masks(x, y, z, a[::-1]))))

    def test_unknown_and_minimum(self):
        d = np.full((HEIGHT, WIDTH), 2.)
        d[179, 311] = 0
        d[181, 321] = .63
        anchor, = _anchors([None]*48+[d], self.p, (48,))
        x = np.array([0., 10., 20., -800., 0.])*.5/400
        z = np.array([.5]*4+[-.1])
        changed, unknown = review(x, np.zeros_like(x), z, anchor, self.k)
        self.assertEqual(unknown.tolist(), [True, False, False, True, True])
        self.assertEqual(changed.tolist(), [False, False, True, False, False])

    def test_targets_and_single(self):
        d = np.zeros((49, HEIGHT, WIDTH), dtype=np.float32)
        d[-1] = 3.
        for v, u in ((6, 6), (3, 9), (9, 3), (2, 2)):
            d[44, 180+v, 312+u] = .6
        t = targets(d, self.p, self.k, self.a)
        self.assertEqual(t['count'].shape, (34, 12, ROWS, COLS))
        self.assertEqual(t['valid'].shape, (12, ROWS, COLS))
        self.assertEqual(t['valid'].sum(), 4)
        self.assertEqual([t[k][-1, -1, 15, 26] for k in FIELDS], [4, 0, 4, 1, 2])
        self.assertFalse(t['count'][0].any())
        self.assertFalse(t['inside'][:, :-1].any())
        anchor, = _anchors(d, self.p, (48,))
        one = measure(d[44], self.p[44], self.k, self.a[-1:], anchor)
        for k in FIELDS:
            np.testing.assert_array_equal(one[k][0], t[k][-1, -1])
