import unittest

import numpy as np
import torch

from experiments.E4_59_recheck.train import select_inputs, objective, choose, head


class SourceHead(unittest.TestCase):
    def setUp(self):
        self.x = {k: np.random.default_rng(n).normal(size=(6, 300, n))
                  for k, n in [("pair", 4), ("g", 8), ("w", 1)]}

    def test_swap_and_roll(self):
        z = select_inputs(self.x, "GP")
        s = select_inputs(self.x, "swap")
        r = select_inputs(self.x, "roll")
        np.testing.assert_array_equal(s[..., :9], z[..., :9])
        np.testing.assert_array_equal(s[:3, :, 9:], z[3:, :, 9:])
        np.testing.assert_array_equal(r[:, 102, 9:], z[:, 107, 9:])
        self.assertFalse(select_inputs(self.x, "W")[..., 1:].any())
        self.assertFalse(select_inputs(self.x, "G")[..., 9:].any())

    def test_witness_and_risk(self):
        raw = torch.zeros((2, 300), dtype=torch.double, requires_grad=True)
        y = torch.zeros_like(raw)
        y[0, 20] = 1.
        loss = objective(raw, y.amax(1), y, y.mean())
        self.assertAlmostEqual(loss.item(), 2*np.log(2))
        loss.backward()
        self.assertLess(raw.grad[0, 20].item(), 0.)
        self.assertGreater(raw.grad[1, 20].item(), 0.)

    def test_top_source(self):
        x = torch.from_numpy(select_inputs(self.x, "GP"))
        model = head(0)
        z, ids = choose(x, model, 0., 1.)
        np.testing.assert_allclose(z, model(x).detach().numpy()[np.arange(6), ids, 0])
