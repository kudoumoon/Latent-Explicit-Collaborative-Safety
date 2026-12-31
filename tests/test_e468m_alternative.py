import unittest

import numpy as np

from experiments.E4_68M_relations import alternative as a


class Alternatives(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[300., 0., 24.], [0., 300., 24.], [0., 0., 1.]])
        self.x = np.array([[0., 0., .15]])
        self.z = np.full((49, 5, 5), .15)
        self.moves = np.array([[.1, 0., 0.], [-.1, 0., 0.], [0., 0., .1]])

    def call(self, t):
        return a.alternatives(self.x, np.stack([self.x]*4), self.moves,
                              self.k, self.z, t)

    def test_active_observation(self):
        for t, width in enumerate((4, 16, 16)):
            keep, counts = self.call(t)
            self.assertTrue((counts[..., 0] == width).all())
            self.assertTrue((counts[..., 1] == counts[..., 2]).all())
            self.assertTrue(keep['positive'][2, 0])
            self.assertFalse(keep['unknown'].any())

    def test_match_needs_correct_stamp(self):
        self.z[45] = 1.
        keep, counts = self.call(0)
        self.assertTrue((counts[..., 1] > 0).all())
        self.assertTrue(keep['wrong'].all())
        self.assertTrue(keep['no_mid'].all())
        self.assertFalse(keep['joint'].any())

    def test_incomplete_endpoint(self):
        self.z[42, 1, 2] = 0.
        keep, counts = self.call(0)
        self.assertTrue(keep['unknown'].all())
        self.assertFalse(keep['positive'].any())
        self.assertFalse(counts.any())

    def test_occlusion_preserves_without_asserting_identity(self):
        self.z[45] = .08
        keep, counts = self.call(0)
        self.assertTrue(keep['joint'].all())
        self.assertTrue(keep['unknown'].all())
        self.assertFalse(keep['positive'].any())
        np.testing.assert_array_equal(counts[..., 1], counts[..., 3])

    def test_window_boundary_unknown(self):
        p = np.array([[0., 0., .15], [1., 0., .15]])
        near, unsure = a.check_middle(p, self.k, self.z[45])
        self.assertEqual(near.tolist(), [True, False])
        self.assertEqual(unsure.tolist(), [False, True])
