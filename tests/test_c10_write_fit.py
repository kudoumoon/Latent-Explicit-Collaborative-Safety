import unittest

import numpy as np
import torch
import torch.nn.functional as F

from experiments.E4_67C10_evidence.field import motion_frame
from experiments.E4_67C10_evidence.write_fit import camera, target, Writer, write_addresses


class TestWrite(unittest.TestCase):
    def test_training_target(self):
        gen = torch.Generator().manual_seed(31)
        a = torch.ones(34, 3)
        a[6] = 0
        mask = torch.rand(34, 18720, generator=gen) > .9
        mask[6] = False
        q = target(mask, a)
        x = torch.randn(18720, dtype=torch.double, generator=gen)
        e = F.binary_cross_entropy_with_logits(x, q)
        t = F.binary_cross_entropy_with_logits(x.expand(33, -1), mask[a[:, 0] > 0].double())
        torch.testing.assert_close(e, t, rtol=0, atol=1e-14)
        ix = torch.randperm(34, generator=gen)
        self.assertTrue(torch.equal(q, target(mask[ix], a[ix])))

    def test_rays_and_output(self):
        gen = torch.Generator().manual_seed(101)
        o, r = torch.randn((2, 12, 30, 52, 3), generator=gen, dtype=torch.double)
        reference, _ = motion_frame(o, r, torch.tensor([[0., 0., 1.]], dtype=torch.double))
        self.assertTrue(torch.equal(reference[0], camera(o, r)))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net = Writer(4).double()
            y = net(torch.ones(13, 30, 52, 4, dtype=torch.double), camera(o, r), 'H')
        self.assertEqual(y.shape, (18720,))

    def test_grid(self):
        x = np.zeros(18720)
        x[-1] = 3
        v = write_addresses(x)
        self.assertEqual(v['block'].item(), 18719)
        for grid, n in [('one', 12), ('four', 3)]:
            a = v[grid]
            self.assertTrue(np.array_equal(a//1560, np.repeat(np.arange(12), n)))
            self.assertEqual(len(np.unique(a)), 12*n)
            self.assertEqual(a[11*n], 18719)
