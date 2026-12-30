import unittest

import numpy as np

from experiments.E4_68G_relations.surface_reply import reduce_tiles


class PhysicalReplyTests(unittest.TestCase):
    def setUp(self):
        self.z = np.broadcast_to(np.array([1., 1.1, .9])[:, None, None, None], (3, 2, 12, 12)).copy()
        self.ray = np.broadcast_to(np.array([1., 0., 2.]), (2, 12, 12, 3)).copy()

    def test_coverage_uses_only_noncentres(self):
        self.z[:, :, 6, 6] = 100.
        self.z[0, 1, 1, 1] = 0.
        result = reduce_tiles(self.z, self.ray)
        np.testing.assert_allclose(result[0], [.1, 0., .2, -.2, 0., -.4, 1.])
        np.testing.assert_allclose(result[1], result[0]*142/143)

    def test_missing_is_distinct_from_static_and_reversal(self):
        self.z[0, 0, :, :] = 0.
        self.z[:, 1, :, :] = 1.
        result = reduce_tiles(self.z, self.ray)
        np.testing.assert_array_equal(result[:, :6], 0.)
        np.testing.assert_array_equal(result[:, 6], [0., 1.])
        self.z[1, 1, :, :] += .07
        moving = reduce_tiles(self.z, self.ray)
        np.testing.assert_allclose(moving[1, :3], -moving[1, 3:6])
        self.assertGreater(moving[1, 0], 0.)

    def test_invalid_depth_aborts(self):
        for bad in (-.01, np.nan):
            self.z[1, 0, 1, 1] = bad
            with self.assertRaisesRegex(ValueError, 'tile values'):
                reduce_tiles(self.z, self.ray)
