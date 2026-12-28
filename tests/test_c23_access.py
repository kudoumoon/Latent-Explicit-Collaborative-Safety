import unittest

import numpy as np

from experiments.E4_67C23_relation import access as a


class Access(unittest.TestCase):
    def test_distinct_slot_winners(self):
        v = np.ones((1, 2, 144, 4))
        h = v.copy()
        self.assertFalse(a.slot(v, h)[0].any())
        h[0, 0, 8, 1] += 1.
        self.assertEqual(a.slot(v, h)[0].sum(), 4)

    def test_both_have_access(self):
        p = np.zeros(144, bool)
        p[1] = True
        win = np.zeros((2, 144, 16), bool)
        x = np.ones((2, 144, 4))
        win[0, 1, 0] = True
        self.assertIsNone(a.choose(p, [1], win, x, x))
        win[0, 4, 1] = True
        self.assertEqual(a.choose(p, [1], win, x, x)[2:], (1, 4))
        win[1, 4, 2] = True
        self.assertIsNone(a.choose(p, [1], win, x, x))

    def test_scale_no_amplification(self):
        x = np.array([[[[2., 0.]], [[0., 1.]]], [[[1., 1.]], [[0., 0.]]]])
        y, _ = a.paired_delta(x)
        np.testing.assert_array_equal(y[0, :, 0], np.eye(2))
        self.assertFalse(y[1].any())
