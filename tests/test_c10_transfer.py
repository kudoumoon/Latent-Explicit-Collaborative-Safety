import unittest
import numpy as np
import torch

from experiments.E4_67C10_evidence.transfer import weights, bounds


class TransferTests(unittest.TestCase):
    def test_ties_template_and_locality(self):
        torch.manual_seed(105)
        a = torch.randn(4, 321, 8, dtype=torch.float64)
        ids = torch.arange(231).reshape(77, 3)
        a[:, :3] = 1.
        v, _ = weights(a, ids)
        self.assertEqual(v.shape, (4, 91, 77, 3))
        np.testing.assert_allclose(v[:, :, 0].numpy(), 1./3)
        a[:, 231] = -a[:, 231]
        other, _ = weights(a, ids)
        torch.testing.assert_close(v[:, 1:], other[:, 1:])
        self.assertGreater((v[:, 0]-other[:, 0]).abs().max(), .1)

    def test_envelope(self):
        key = np.array([0, 1, 1, 2, 2, 2])
        lo, hi = bounds(key, key, np.ones(6))
        self.assertTrue(lo[0] < 1/3 < hi[0])
        self.assertTrue(lo[1] < 2/3 < hi[1])
        self.assertEqual(lo[2], hi[2])
        self.assertEqual(lo[2], 1.)
        self.assertAlmostEqual(hi[0]+lo[1], 1.)
        self.assertTrue((hi[3:] == 0).all())
