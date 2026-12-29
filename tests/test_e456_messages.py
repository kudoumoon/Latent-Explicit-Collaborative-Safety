import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(torch is not None, "requires the HY analysis environment")
class Decomposition(unittest.TestCase):
    def test_raw_to_scores(self):
        from experiments.E4_56_flow import messages as m, pool as p
        torch.manual_seed(456)
        torch.set_num_threads(1)

        def rand(*dims):
            return torch.randn(*dims, dtype=torch.float64)

        with patch.multiple(p, N=20, D=8, S=5, DIMS=(96, 27)), patch.multiple(m, N=20, D=8, S=5):
            d = rand(8, 12)
            w = p.Windows(rand(13, 2, 3, 3, 5), d)
            g = rand(1, 6, 2, 123)
            gate = rand(4, 8)
            layer = torch.nn.Linear(8, 8).double()
            first = dict(q=rand(2, 20, 4), k=rand(2, 24, 4), v=rand(2, 24, 4))
            second = dict(q=rand(2, 20, 4), k=rand(2, 24, 4), v=rand(2, 24, 4))
            second["v"][:, :4] = first["v"][:, :4]
            sl = slice(0, 2)
            x, y = [m.pooled(entry, sl, w.rows, "cpu") for entry in (first, second)]
            xx, yy = m.products(x, x), m.products(y, y)
            delta = m.changes(x, y, xx, yy)
            for mat in (None, rand(4, 4, 4)):
                grad = m.pullback(g, d, mat, gate, layer.weight, 2)
                values = m.contract(delta, grad, 0, sl)
                check = (values[..., 0, :, :]+values[..., 1, :, :]).sum((1, 2))
                order = values[..., 2, :, :].sum((1, 2))
                wgt = values[..., 0, :, :].sum((1, 2))

                def direct(u, v):
                    attn = (u["q"] @ u["k"].transpose(-1, -2)*.5).softmax(-1)
                    a = attn[:, :, 4:]
                    mass = a.sum(2, keepdim=True)*a.sum(1, keepdim=True)/a.sum((1, 2), keepdim=True)
                    data = []
                    for j in range(4):
                        z = (a-mass)[:, :, j*5:j*5+5] @ v["v"][:, 4+j*5:4+j*5+5]
                        z = z.transpose(0, 1).reshape(4, 5, 2, 4)
                        if mat is not None:
                            z = torch.einsum("tij,tsrj->tsri", mat, z)
                        msg = layer(z.flatten(-2))*gate[:, None]
                        obs = p_windows.measure(msg)
                        data.append(torch.stack([(obs[:, None, :96]*g[0, :, :, :96]).sum(-1),
                                                 (obs[:, None, 96:]*g[0, :, :, 96:]).sum(-1)], 1))
                    return torch.stack(data, 1)

                p_windows = w
                base, changed = direct(first, first), direct(second, second)
                torch.testing.assert_close(check, changed-base, atol=1e-10, rtol=1e-10)
                torch.testing.assert_close(wgt-order, direct(second, first)-base,
                                           atol=1e-10, rtol=1e-10)
                torch.testing.assert_close(wgt+order, changed-direct(first, second),
                                           atol=1e-10, rtol=1e-10)
                self.assertTrue((values[:, :, 0, :, :, 1] == 0.).all())


if __name__ == "__main__":
    unittest.main()
