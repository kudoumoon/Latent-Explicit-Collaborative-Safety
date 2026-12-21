import unittest

import numpy as np


class WindowTests(unittest.TestCase):
    def test_extruded_shell(self):
        from experiments.E4_53_segment.features import shell
        for start, end in [(0, .4), (.4, .6), (.6, .8)]:
            xyz, groups = shell([0., 1., start, end])
            self.assertEqual(set(groups), {0, 1, 2})
            for limit, inside in [(start, False), (end, True)]:
                r2 = xyz[:, 0]**2 + np.maximum(0., xyz[:, 1] - limit)**2
                r2 += np.maximum(abs(xyz[:, 2]) - .30, 0.)**2
                self.assertTrue(((r2 < .20**2) == inside).all())

    def test_projection_excludes_unseen(self):
        from experiments.E4_53_segment.features import projection
        from experiments.E4_53_segment.scene import K
        xyz = np.array([[0., 0., 1.], [0., 0., -1.], [2., 2., 1.]])
        mask, counts = projection(xyz, np.arange(3), np.eye(4), K)
        np.testing.assert_equal(counts, [1, 0, 0])
        self.assertEqual(mask.sum(), 1.)
        self.assertEqual(mask[0, 15*52 + 26], 1.)

    def test_time_grid_and_band_order(self):
        from experiments.E4_53_segment.features import local, times
        w = np.zeros((13, 2, 3, 3, 5))
        w[:, 0, 1, 0, 4] = 1
        v = np.arange(13.)[:, None, None] * np.arange(5.)[None, :, None]
        out = local(w, v, exact=True)
        np.testing.assert_allclose(out[0, 1, ::3], [0, 5, 13, 21])
        np.testing.assert_allclose(out, local(times(w), times(v)))
        self.assertEqual(out[1].sum(), 0.)
        v[3, 4] += 11
        w[3] = 0.
        self.assertFalse(np.allclose(local(w, v, True), local(times(w), times(v))))
