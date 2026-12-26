import unittest

import numpy as np
import torch

from experiments.E4_67C9_motion import pixel
from experiments.E4_67C9_motion.content import describe_all


class TestPixel(unittest.TestCase):
    def test_motion_and_raw(self):
        # A step occurs at every timestamp in a distinct tile. Anchor-only
        # changes miss the absolute motion in a transient between two anchors.
        rgb = np.zeros((49, 360, 624, 3), dtype=np.uint8)
        for t in range(1, 49):
            rgb[t:, :12, 12*t:12*(t+1), 0] = 255
        rgb[3, :12, :12, 0] = 255
        rgb[:, :12, :12, 1] = 255
        rgb[8, 13, 27, 2] = 128
        # Equal speed opposite horizontal shifts of a linear intensity ramp.
        for t in range(49):
            rgb[t, 24:36, :12, 0] = np.arange(12)+100-t
            rgb[t, 36:48, :12, 0] = np.arange(12)+100+t
        rgb.setflags(write=False)
        values = pixel.features(rgb)
        raw, v = values['raw'], values['motion']
        self.assertEqual(set(values), {'raw', 'motion'})
        self.assertEqual(raw.shape, (13, 30, 52, 432))
        self.assertEqual(v.shape, (13, 30, 52, 24))
        self.assertEqual(raw.dtype, np.float64)
        self.assertEqual(v.dtype, np.float64)
        np.testing.assert_array_equal(raw[2, 1, 2].reshape(12, 12, 3),
                                      rgb[8, 12:24, 24:36]/255.)
        np.testing.assert_array_equal(v[0, ..., 3:], 0.)
        np.testing.assert_array_equal(v[0, 0, 0, :3], [0., 1., 0.])
        np.testing.assert_array_equal(v[1, 0, 0, :9], [.25, 1., 0., 0., 0., 0., .5, 0., 0.])
        expected = np.zeros((13, 48))
        for t in range(1, 49):
            expected[(t-1)//4 + 1, t-1] = .25
        np.testing.assert_array_equal(v[:, 0, 1:49, 3], expected)
        np.testing.assert_array_equal(v[:, 0, 1:49, 6], expected)
        np.testing.assert_array_equal(v[:, 0, :, 9:], 0.)
        np.testing.assert_allclose(v[1:, 2, 0, 9], -1./255**2)
        np.testing.assert_allclose(v[1:, 3, 0, 9], 1./255**2)
        np.testing.assert_allclose(v[1:, 2:4, 0, 15], 1./255**2)
        np.testing.assert_array_equal(v[1:, 2:4, 0, 12:15], 0.)

    def test_pool_matches_content(self):
        rng = np.random.default_rng(456)
        x = rng.integers(0, 256, (13, 30, 52, 3)).astype(np.float64)
        w = rng.integers(0, 145, x.shape[:-1], dtype=np.int32)
        w[[0, 5, 9, 10, 11, 12]] = 0
        x.setflags(write=False)
        w.setflags(write=False)
        ref = describe_all(torch.tensor(x, dtype=torch.bfloat16), w)
        result = pixel.pool(x, w)
        self.assertEqual(set(result), {'global', 'local', 'shift'})
        for name, values in result.items():
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(values.shape, (9,))
            np.testing.assert_allclose(values, ref[name], rtol=0, atol=1e-12)
        missing = pixel.pool(x, np.zeros_like(w))
        np.testing.assert_array_equal(missing['global'], result['global'])
        np.testing.assert_array_equal(missing['local'], 0.)
        np.testing.assert_array_equal(missing['shift'], 0.)

    def test_precision_and_validation(self):
        w = np.zeros((13, 30, 52), dtype=np.int32)
        w[0, 0, 0] = 1
        values = np.ones((13, 30, 52, 1), dtype=np.float64)
        values[0, 0, 0] += 2.**-29
        self.assertGreater(pixel.pool(values, w)['local'][0], 0.)
        with self.assertRaises(ValueError):
            pixel.features(np.zeros((48, 360, 624, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            pixel.pool(values.astype(np.float32), w)
        values[4, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            pixel.pool(values, w)
