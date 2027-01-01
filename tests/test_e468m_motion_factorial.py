import unittest

import numpy as np

from experiments.E4_68M_relations import motion_factorial as mf


class MotionFactorial(unittest.TestCase):
    def test_shift_and_reversal(self):
        mask = np.array([[1, 0, 1, 1]], bool)
        orig = np.random.default_rng(49).normal(size=(1, 3, 4, 3))
        real = np.full_like(orig, .7)
        f = mf.fields(orig, real, mask)
        for m in mf.MODES:
            np.testing.assert_array_equal(f[m][:, :, 1], orig[:, :, 1])
        for m in ('both', 'flat', 'reverse'):
            np.testing.assert_allclose(f[m], f['both'])
        np.testing.assert_allclose(f['shape'][0][:, mask[0]].mean(1),
                                   orig[0][:, mask[0]].mean(1))
        np.testing.assert_allclose(f['mean'][0][:, mask[0]].mean(1), .7)

    def test_strict_boundary(self):
        mask = np.array([[1, 1, 1, 0]], bool)
        base = np.ones((1, 1, 4), bool)
        lo = np.array([[[-.002, -.001, -.004, np.nan]]])
        hi = np.array([[[.002, 0., -.003, np.nan]]])
        b = mf.envelope(base, mask, lo, hi)
        self.assertEqual(b['possible'].tolist(), [[[True, False, True, True]]])
        self.assertEqual(b['certified'].tolist(), [[[False, False, True, True]]])

    def test_ambiguous_first(self):
        bits = np.ones((1, 1, 3), bool)
        pos = np.array([[[0, 1, 0]]], bool)
        _, _, _, ties = mf.read(bits, np.ones((3, 1, 3)), [(np.ones(1), np.zeros(1))]*3,
                                np.zeros((1, 1)), np.zeros((1, 1), bool), pos)
        self.assertEqual(ties, dict(multiple=1, any_right=1, all_right=0, chosen=0))
