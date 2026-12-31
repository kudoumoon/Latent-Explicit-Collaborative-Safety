import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import consequence as c


class Consequence(unittest.TestCase):
    def test_physics(self):
        p = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
        h = p.new_zeros(1)
        actions = p.new_tensor([[[0., 0., 0.], [1., 0., 0.], [.8, 0., 0.], [-1., 0., 0.]]])
        d = c.swept(p, h, actions, p*0)
        np.testing.assert_allclose(d, [[.8, -.2, 0., .8]], atol=1.e-10)
        moved = c.swept(p, h, actions, p)
        np.testing.assert_allclose(moved, [[.8]*4], atol=1.e-10)
        np.testing.assert_allclose(c.swept(p, h+.2, actions[:, 1:2], p*0), 0., atol=1.e-10)

    def test_grad(self):
        t = torch.double
        p = torch.tensor([[1., .3, 0.]], dtype=t)
        v = torch.tensor([[-.1, -.01, 0.]], dtype=t, requires_grad=True)
        actions = torch.tensor([[[.63, .09, 0.], [1.8, .11, 0.]]], dtype=t)
        self.assertTrue(torch.autograd.gradcheck(lambda x: c.swept(p, p.new_zeros(1), actions, x), v))

    def test_bound(self):
        t = torch.tensor
        v = c.violation(t([.4, -.1, 0.]), t([.1, 0., -.1]), t([.3, .3, .2]))
        np.testing.assert_allclose(v, [.1, -.1, 0.], atol=1.e-7)

    def test_interchange_rows(self):
        x = np.arange(2*1560).reshape(2, 1560, 1)
        y = c.appearance('shifted', x, np.arange(2), np.array([51, 52]))
        self.assertEqual(y.tolist(), [[25], [1638]])

    def test_small_fit(self):
        t = lambda *s: torch.zeros(*s, dtype=torch.float64)
        x = t(4, 1)+1.
        p = t(4, 3)
        p[:, 0] = 1.
        plane = torch.eye(3, dtype=x.dtype)[None].repeat(4, 1, 1)
        a = t(4, 1, 3)
        a[..., 0] = .5
        for avg in [None, (t(1, 4)+.25)]:
            n = 1 if avg is not None else 4
            w, trace, steps = c.train(x, p, t(4), a, plane, t(n, 1)+.1, t(n, 1)+.1,
                                      t(n)+1./n, avg)
            self.assertTrue(steps and trace[0, 0] > trace[-1, 0])
            self.assertAlmostEqual(w[0, 0], -1., places=2)
