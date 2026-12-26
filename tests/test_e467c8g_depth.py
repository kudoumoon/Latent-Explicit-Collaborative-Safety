from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C8G_memory.depth import blocks, confirm, histogram, sha


class DepthTest(unittest.TestCase):
    def test_c2_address_order_and_suffix_isolation(self):
        for n, count in ((29, 3), (45, 7)):
            raw = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None],
                                  (n, 480, 832)).copy()
            raw[8, 32+2, 64+3] = np.float32(.375)
            raw[4*count+1:] = np.nan
            x = blocks(raw)
            self.assertEqual(x.shape, (count*390, 32, 32))
            self.assertEqual(x.dtype, np.float64)
            self.assertEqual(x[390+26+2, 2, 3], .375)
            for j in range(count):
                self.assertTrue(np.array_equal(x[390*j:390*(j+1)].reshape(15, 26, 32, 32)
                                               .transpose(0, 2, 1, 3).reshape(480, 832),
                                               raw[4*(j+1)]))

    def test_exact_depth_and_only_hist_loaded(self):
        tiles = np.zeros((2, 32, 32))
        tiles[1, 0, :5] = [.001, .05, 3.999, 4., 9.]
        bins = np.zeros((2, 82))
        bins[0, 81] = 1024
        bins[1, [0, 1, 79, 80, 81]] = [1, 1, 1, 2, 1019]
        bins /= 1024
        np.testing.assert_array_equal(histogram(tiles), bins)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fake.npz'
            np.savez(path, hist=bins, count=np.array([None]), labels=np.array([None]))
            confirm(tiles, path, sha(path))
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                confirm(tiles, path, 'bad')
            tiles[1, 0, 0] = .35
            with self.assertRaisesRegex(ValueError, 'histogram'):
                confirm(tiles, path, sha(path))

    def test_bad_shape_and_bad_pixel(self):
        with self.assertRaises(ValueError):
            blocks(np.zeros((13, 480, 832)))
        with self.assertRaises(ValueError):
            blocks(np.broadcast_to(-1., (29, 480, 832)))
