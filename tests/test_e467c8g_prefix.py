import unittest

import numpy as np
import torch

from experiments.E4_67C8G_memory.prefix import snapshot, reduce_h, commits


class PrefixTest(unittest.TestCase):
    def test_no_future_input(self):
        rgb = np.arange(45)
        path = rgb[::4].copy()
        a, b = snapshot(rgb, path, 13)
        rgb[:] = 0
        path[:] = 0
        np.testing.assert_array_equal(a, np.arange(13))
        np.testing.assert_array_equal(b, np.arange(0, 13, 4))
        self.assertEqual(commits(29), [13])
        self.assertEqual(commits(45), [13, 29])
        with self.assertRaises(ValueError):
            snapshot(np.arange(29), np.arange(8), 29)

    def test_time_slots(self):
        h = torch.arange(4, dtype=torch.bfloat16).reshape(-1, 1, 1, 1).expand(4, 30, 52, 2048)
        for n, t in [(13, [1, 2, 3]), (29, [0, 1, 2, 3])]:
            x = reduce_h(h, n)
            self.assertEqual(x.dtype, np.float64)
            np.testing.assert_array_equal(x[:, 0], np.repeat(t, 390))
