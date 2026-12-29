import unittest

import torch

from experiments.E4_67C10_evidence.field import Field, normalize, nominations, rgb_visual


class FieldTests(unittest.TestCase):
    def test_single_and_monotone(self):
        torch.manual_seed(100)
        net = Field(3).double()
        x = normalize(torch.randn(13, 3, 6, 3))
        o, r = torch.randn(2, 12, 3, 6, 3, dtype=torch.float64)
        a = torch.tensor([[0., 0., .2], [0., 0., 1.], [0., 0., 0.]], dtype=torch.float64)
        for mode in ('H', 'global_H', 'shift_H'):
            q = net(x, o, r, a, mode)
            self.assertTrue((q[0] <= q[1]).all())
            torch.testing.assert_close(net(x, o, r, a[:1], mode)[0], q[0])
            self.assertTrue((nominations(q, a)[2] == 0).all())
            q.sum().backward()
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))

    def test_rgb_address(self):
        pixels = torch.zeros((49, 360, 624, 3), dtype=torch.uint8)
        pixels[4, 24, 48] = 255
        x = rgb_visual(pixels)
        self.assertEqual(x.shape, (13, 30, 52, 864))
        self.assertEqual(float(x[1, 2, 4, 0]), .5)
        self.assertEqual(float(x[1, 2, 4, 432]), .25)
        self.assertEqual(float(x[2, 2, 4, 432]), .25)

    def test_distinct_address(self):
        p = torch.eye(3, dtype=torch.float64)
        q = nominations(p, p)
        torch.testing.assert_close(q[:, 0], torch.arange(3, dtype=torch.float64))
