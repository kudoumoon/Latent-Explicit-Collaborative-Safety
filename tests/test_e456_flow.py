"""Direct small-tensor reference calculations for the read-only E4.56 observers."""
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(torch is not None, "requires the HY analysis environment")
class FlowMeasurements(unittest.TestCase):
    def setUp(self):
        from experiments.E4_56_flow import pool
        self.mod = pool
        self.patch = patch.multiple(pool, S=5, N=20, D=8, DIMS=(96, 27))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        torch.manual_seed(456)
        self.w = torch.randn(13, 2, 3, 3, 5, dtype=torch.float64)
        self.w[1, 1, 1, 1].zero_()
        self.coef = torch.randn(8, 12, dtype=torch.float64)
        self.obj = pool.Windows(self.w, self.coef)

    def test_phase(self):
        x = torch.randn(4, 5, 8, dtype=torch.float64)
        ref = []
        for q in range(2):
            for s in range(3):
                base, c = [], []
                for t in range(4):
                    w = self.w[[0] if t == 0 else range(4*t-3, 4*t+1), q, s]
                    z = w @ (x[t]-x[t].mean(0))
                    base.append(z.mean(0))
                    if t:
                        a = (z @ self.coef).reshape(4, 3, 4, 3)
                        c.append(sum(a[i, :, i] for i in range(4))/4-a.mean((0, 2)))
                ref.append(torch.cat([torch.stack(base).flatten(), torch.stack(c).flatten()]))
        torch.testing.assert_close(self.obj.measure(x), torch.stack(ref), rtol=1e-12, atol=1e-12)
        alt = x.clone()
        alt[0] *= -2
        torch.testing.assert_close(self.obj.measure(alt)[:, -27:], self.obj.measure(x)[:, -27:])

    def test_all_sources_against_unpooled(self):
        torch.set_num_threads(1)
        q = torch.randn(2, 20, 4, dtype=torch.float64)
        k, v = torch.randn(2, 2, 23, 4, dtype=torch.float64)
        a = ((q @ k.transpose(1, 2))/2).softmax(2)
        y = (a @ v).transpose(0, 1).reshape(1, 20, 8)
        pooled, vol, mass, err = self.mod.split_sources(q, k, v, y, self.obj)
        self.assertLess(err[0].item(), 1e-22)
        a_vis = a[:, :, 3:]
        torch.testing.assert_close(mass[:, 0], a_vis.sum((1, 2)))
        torch.testing.assert_close(vol, a_vis.reshape(2, 4, 5, 4, 5).sum((2, 4))/5)
        gate = torch.randn(4, 8, dtype=torch.float64)
        rot = torch.randn(4, 4, 4, dtype=torch.float64)
        mod = torch.nn.Linear(8, 8).double()
        parts = self.mod.map_sources(pooled, mod, gate, rot, self.obj)
        common = a_vis.sum(2, keepdim=True)*a_vis.sum(1, keepdim=True)/a_vis.sum((1, 2), keepdim=True)

        def direct(z, bias=False):
            x = z.transpose(0, 1).reshape(4, 5, 2, 4)
            result = torch.einsum("tij,tsrj->tsri", rot, x).flatten(-2)
            result = torch.nn.functional.linear(result, mod.weight, mod.bias if bias else None)
            return self.obj.measure(gate[:, None]*result)
        for i, side in enumerate([a_vis-common, common]):
            for g in range(4):
                sl = slice(g*5, g*5+5)
                exp = direct(side[:, :, sl] @ v[:, 3:][:, sl])
                torch.testing.assert_close(parts[4*i+g], exp, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(parts[8], direct(a[:, :, :3] @ v[:, :3]), atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(parts.sum(0), direct(a @ v, True), atol=1e-11, rtol=1e-11)
        zero = self.mod.split_sources(q*0, k, v, y, self.obj)[0]
        self.assertLess(max(float(slot[:4].abs().max()) for slot in zero), 1e-12)


if __name__ == "__main__":
    unittest.main()
