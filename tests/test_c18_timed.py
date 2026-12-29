import unittest

import numpy as np

from experiments.E4_67C18_validity import timed as f


class TimeSupport(unittest.TestCase):
    def test_reference_identity_and_retreat(self):
        w, travel = f.panel.setup(0)
        x = f.panel.at(w, 'remove0', travel, 12)
        static, fixed = f.reference(x, np.array([1]), 0.)
        shifted, later = f.reference(x, np.array([1]), .1)
        self.assertFalse(np.isfinite(static[:3]).any())
        self.assertTrue(np.isfinite(static[5, 0]))
        self.assertFalse(np.isfinite(shifted[5]).any())
        self.assertGreater(later[5], fixed[5])

    def test_conditional_compression(self):
        xyz = np.random.default_rng(813).uniform((-.6, 0., .6), (.6, 1., 1.4), size=(1024, 3))
        w, _ = f.panel.setup(1)
        motion = (w.axes[:, None]*np.array(f.d.LENGTHS)[None, :, None]).reshape(6, 2)
        lo, hi = f.intervals(xyz, motion)
        one, four, structural = f.compress(xyz, 0, w.axes, lo)
        self.assertTrue(set(one) <= set(four))
        self.assertLessEqual(len(structural), 4)
        for i, bound in enumerate(f.V):
            left, right = f.query(xyz, structural, 'source', motion, bound)
            np.testing.assert_allclose(left, lo[i][:, structural], atol=1e-9, rtol=0.)
            np.testing.assert_allclose(right, hi[i][:, structural], atol=1e-9, rtol=0.)
            np.testing.assert_array_equal(np.isfinite(left).any(-1), np.isfinite(lo[i]).any(-1))

    def test_empty(self):
        w, _ = f.panel.setup(1)
        motion = (w.axes[:, None]*np.array(f.d.LENGTHS)[None, :, None]).reshape(6, 2)
        lo, _ = f.intervals(np.array([[0., 2., .99]]), motion)
        self.assertEqual(f.compress(np.zeros((1, 3)), 1, w.axes, lo)[2], [])
        result = f.query(np.zeros((1, 3)), [], 'source', motion, .1)
        self.assertEqual(result[0].shape, (6, 0))
