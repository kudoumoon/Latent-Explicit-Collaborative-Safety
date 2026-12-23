import unittest
import numpy as np
import torch
from experiments.E4_59_recheck.train import objective
from experiments.E4_60_dual.train import align, design, choices, loss


class Dual(unittest.TestCase):
    def test_losses_partition_original(self):
        z = torch.linspace(-3., 3., 600, dtype=torch.double).reshape(2, 300)
        hits = (z > 1.).double()
        y = hits.amax(1)
        old = objective(z, y, hits, hits.mean())
        new = loss(z, "L", hits, hits.mean()) + loss(z, "R", y)
        torch.testing.assert_close(old, new)

    def test_identity_not_order(self):
        a = dict(panel="warp", layout=1, state="UV", path="U", end_m=.4)
        b = dict(a, panel="uniform")
        self.assertEqual(align([a, b], [b, a]), [a, b])
        for refs in ([a, a], [a], [a, b, dict(b, path="V")]):
            with self.assertRaises(ValueError):
                align([a, b], refs)

    def test_whole_slot(self):
        z = np.arange(900).reshape(3, 300)
        a, b = choices(z, np.array([0, 199, 201]))
        np.testing.assert_array_equal(a, [299]*3)
        np.testing.assert_array_equal(b, [299, 299, 199])

    def test_other_route_only(self):
        x = {k: np.random.default_rng(n).normal(size=(6, 300, n))
             for k, n in [("pair", 4), ("g", 8), ("w", 1)]}
        a, b = design(x, "L"), design(x, "X")
        np.testing.assert_equal(a[..., :9], b[..., :9])
        np.testing.assert_equal(a[:3, :, 9:], b[3:, :, 9:])
        self.assertFalse(a[..., 1:9].any())
