"""Synthetic C11-B6 controls. No historical depth or model inputs."""
import unittest

import numpy as np

from experiments.E4_67C11_value.background import rank


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((49, 360, 624, 3), dtype=np.uint8)
        self.d = np.zeros((360, 624))
        self.k = np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.cell = 15*52 + 26  # Pixel (186, 318).

    def scores(self):
        return rank(self.rgb, self.d, self.k, self.pose)

    def test_empty_warp_still_scores_raw_and_thirteen_tick_median(self):
        self.rgb[:24:4, 6, 6] = [0, 255, 0]
        self.rgb[24:48:4, 6, 6] = [255, 0, 30]
        self.rgb[-1, 6, 6] = [10, 5, 255]
        self.rgb[1::4, 6, 6] = 255  # Ignored.
        result = self.scores()
        self.assertEqual(set(result), {'warp', 'mask', 'patch', 'mean', 'raw', 'median'})
        for values in result.values():
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(values.shape, (18720,))
        for name in ('warp', 'patch', 'mean'):
            np.testing.assert_array_equal(result[name], -1.)
        np.testing.assert_array_equal(result['mask'], 0.)
        self.assertAlmostEqual(result['raw'][0], (10+250+255)/765)
        # Median RGB is (10, 5, 30) at this centre.
        self.assertAlmostEqual(result['median'][0], (10+250+30)/765)
        self.assertAlmostEqual(result['median'][6*1560], (245+5)/765)

    def test_dense_identity_matches_b4_address_order_and_uint8_extremes(self):
        self.d.fill(2.)
        self.rgb[-1] = 255
        self.rgb[:48:4] = 255
        self.rgb[0, 6, 6] = 0
        self.rgb[20, 186, 318] = [0, 255, 255]
        self.rgb[44, 354, 618] = 0
        for data in (self.rgb, self.d, self.pose, self.k):
            data.flags.writeable = False
        result = self.scores()
        expected = np.zeros(18720)
        expected[[0, 5*1560+self.cell, -1]] = [1., 1./3, 1.]
        np.testing.assert_array_equal(result['mask'], 1.)
        for name in ('warp', 'raw', 'median'):
            np.testing.assert_array_equal(result[name], expected)
        np.testing.assert_allclose(result['patch'], expected/144)
        np.testing.assert_array_equal(result['patch'], result['mean'])

    def test_axial_translation_compensates_and_rejects_outside_and_behind(self):
        self.pose[0, :3, 3] = [.1, -.1, 0.]
        self.pose[4, 0, 3] = 3.
        self.pose[8, 2, 3] = 3.
        self.d[174, 330] = 2.
        self.rgb[48, 174, 330] = self.rgb[0, 186, 318] = [50, 200, 50]
        result = self.scores()
        self.assertEqual(result['mask'][self.cell], 1.)
        self.assertEqual(result['warp'][self.cell], 0.)
        self.assertAlmostEqual(result['raw'][self.cell], 300/765)
        np.testing.assert_array_equal(result['patch'][1560:3*1560], -1.)

    def test_inverse_camera_rotation_and_half_pixel_rounding(self):
        self.k[0, 0] = self.k[1, 1] = 256.
        self.pose[0, :3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        self.pose[0, :3, 3] = [1./256, -1./256, 0.]
        self.d[198, 294] = 2.
        # The old projection (330.5, 210.5) rounds to the even grid centre.
        self.rgb[0, 210, 330] = 255
        result = self.scores()
        cell = 17*52 + 27
        self.assertEqual(result['mask'][:1560].sum(), 1.)
        self.assertEqual(result['warp'][cell], 1.)

    def test_z_buffer_nearer_beats_smaller_raster_id_then_lowest_id_breaks_tie(self):
        self.pose[0, 0, 3] = .1
        # Both project to x=318, with the nearer white point second in raster.
        self.d[186, 330] = 2.
        self.d[186, 342] = 1.
        self.rgb[48, 186, 342] = 255
        result = self.scores()
        self.assertEqual(result['warp'][self.cell], 1.)
        self.assertEqual(result['patch'][self.cell], 1./144)
        self.assertEqual(result['mean'][self.cell], 1.)
        self.pose[0, :3, 3] = [0., 0., -2.]
        self.d.fill(0.)
        self.d[186, 317:320] = 1.
        self.rgb[48, 186, 317:320] = [[255, 0, 0], [0, 0, 0], [255, 255, 255]]
        result = self.scores()
        self.assertEqual(result['warp'][self.cell], 1./3)
        for name, scores in self.scores().items():
            np.testing.assert_array_equal(result[name], scores)

    def test_patch_includes_off_centre_pixels_and_counts_the_full_area(self):
        self.d[11, 10:13] = 2.
        self.rgb[0, 11, 10:12] = 255
        result = self.scores()
        np.testing.assert_array_equal(result['mask'], 0.)
        np.testing.assert_array_equal(result['warp'], -1.)
        np.testing.assert_array_equal(result['patch'][:3], [2./144, 0., -1.])
        np.testing.assert_array_equal(result['mean'][:3], [1., 0., -1.])

    def test_near_plane_and_invalid_inputs(self):
        self.d[6, 6] = .05
        self.assertEqual(self.scores()['mask'][0], 0.)
        for value in (-1., np.inf, np.nan):
            self.d[0, 0] = value
            with self.assertRaises(ValueError):
                self.scores()
        self.d.fill(1.)
        with self.assertRaises(ValueError):
            rank(self.rgb, self.d[None], self.k, self.pose)
        with self.assertRaises(ValueError):
            rank(self.rgb.view(np.int8), self.d, self.k, self.pose)
        self.pose[0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            self.scores()


if __name__ == '__main__':
    unittest.main()
