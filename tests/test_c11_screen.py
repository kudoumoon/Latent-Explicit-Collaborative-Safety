import unittest
import numpy as np
from experiments.E4_67C11_value.unique import counts, foreground, CELLS
from experiments.E4_67C11_value.screen import shifted, support, losses


class EvidenceScreen(unittest.TestCase):
    def test_invalid_ties_boundary(self):
        d = np.array([[1., .5, 1., .5, 14.], [2., .5, 1.16, .1, 3.], [3., 1., 2., 0., 1.]])
        x, v = foreground(d)
        self.assertEqual(np.argwhere(x).tolist(), [[0, 0], [2, 4]])
        self.assertEqual(v.tolist(), [True, True, True, False, True])
        np.testing.assert_array_equal(foreground(d[::-1])[0][::-1], x)
        with self.assertRaises(ValueError):
            foreground(-d)

    def test_counts_and_reversal(self):
        hit = np.zeros((34, 4*CELLS+1, 9), dtype=bool)
        hit[0, -1, 1] = hit[33, 2, 8] = True
        packed = np.packbits(hit, axis=0)
        v = dict(hit=packed, supported=packed)
        x = counts(v, [2, 4*CELLS]).reshape(34, 3, 9, 2)
        self.assertEqual(x.sum(), 4)
        self.assertEqual(x[0, 1, 1].sum(), 2)
        self.assertEqual(x[33, 0, 8].sum(), 2)
        np.testing.assert_array_equal(counts(v, [4*CELLS, 2]), x.reshape(34, -1))
        self.assertFalse(counts(v, np.empty(0, dtype=int)).any())
        with self.assertRaises(ValueError):
            counts(v, [1, 1])

    def test_ceiling(self):
        groups = np.array([[2, 0, 1]])
        y = np.array([[1, 0], [0, 0], [-1, 1]])
        now = np.full((3, 2), -1.)
        scenes = np.array([0, 0, 0])
        x = np.zeros((3, 2, 1))
        x[0, 0] = x[1, 0] = 1
        np.testing.assert_array_equal(shifted(shifted(x, groups, 1), groups, 2), x)
        r = support(x, y, now, groups, scenes, np.ones_like(y))
        self.assertEqual((r['miss'], r['supported_miss'], r['free']), (2, 1, 1))
        self.assertEqual(r['cross_history']['both'], 1)
        self.assertEqual(r['within_history']['only_block'], 1)
        s = losses(np.tile(now, (2, 1)), np.tile(y, (2, 1)), np.tile(now, (2, 1)),
                   np.repeat([0, 1], 3))
        self.assertEqual(s['scene_delta'], 0.)
        self.assertGreater(s['brier'], r['brier_gain_ceiling'])
