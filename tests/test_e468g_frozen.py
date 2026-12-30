import unittest

import torch

from experiments.E4_68G_relations.frozen import reset_address
from experiments.E4_68G_relations.model import Event


class TestFrozenTransport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(904)
        self.i = torch.randint(0, 5, (2, 5, 5, 4), dtype=torch.int32)
        self.w = torch.rand(self.i.shape)*.22
        self.i[:, :, 2], self.w[:, :, 2] = -1, 0.
        self.i[..., 3], self.w[..., 3] = -1, 0.

    def test_preserve_weights_empty_rows_and_repeated_destinations(self):
        before = self.i.clone()
        new, w = reset_address(self.i, self.w)
        self.assertTrue(torch.equal(self.i, before))
        self.assertTrue(w is self.w)
        self.assertTrue(torch.equal(new < 0, self.i < 0))
        self.assertTrue(torch.all(new[:, :, 3, :3] == 3))
        self.assertTrue(torch.all(new[:, :, 2] == -1))
        self.assertTrue(torch.equal(new, reset_address(new, w)[0]))

    def test_no_invalid_or_renormalized_edges(self):
        for x in (5, -1):
            self.i[0, 1, 3, 2] = x
            with self.assertRaisesRegex(ValueError, 'edges'):
                reset_address(self.i, self.w)

    def test_matches_existing_mass_path_at_fixed_parameters(self):
        net = Event('early', channels=6, width=3).eval()
        x = torch.randn(2, 5, 5, 6)
        z = (torch.randn(2, 5, 5, 16), torch.randn(2, 2, 4), -torch.rand(2, 2, 25),
             torch.rand(2, 2, 25), torch.randn(2, 2))
        original = net(x, (*z, self.i, self.w))
        changed = net(x, (*z, *reset_address(self.i, self.w)))
        self.assertFalse(torch.allclose(original[0], changed[0]))
        self.assertTrue(torch.allclose(original[0]-original[4], changed[0]-changed[4], atol=1.e-6))
        net.mode = 'mass'
        for a, b in zip(changed, net(x, (*z, self.i, self.w)), strict=True):
            self.assertTrue(torch.equal(a, b))
