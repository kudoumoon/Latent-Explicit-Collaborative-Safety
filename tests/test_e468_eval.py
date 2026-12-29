import unittest

import numpy as np
import torch

from experiments.E4_68A_relation import train, evaluate


class Evaluation(unittest.TestCase):
    def test_mixed_center(self):
        torch.manual_seed(68)
        torch.set_num_threads(1)
        x = torch.randn(1, 9, 4, 2, 2, 5, dtype=torch.double)
        g = torch.randn(1, 3, 9, 12, dtype=torch.double)
        m = train.net.Reader(dim=5).double()
        cache = train.forecast(m, x, g)
        pack = {k: np.broadcast_to(v.numpy(), (336, *v.shape[1:])) for k,v in cache.items()}
        flags = np.zeros((168, 2, 3), bool)
        flags[0, 0] = (False, True, False)
        sealed = evaluate.decode(pack, flags)
        with torch.no_grad():
            for n in range(1, 4):
                f = torch.rand(1, n, 9)>.5
                f[0, :, 4] = torch.from_numpy(flags[0, 0, :n])
                a, b, c, *_ = m(x, g[:, :n], f)
                for name, value in [('risk', a.logsumexp(1).sigmoid()),
                                    ('q', c[:, -1].sigmoid()), ('site', b.logsumexp(1))]:
                    for p, i in [('', 0), ('post_', 5)]:
                        np.testing.assert_allclose(sealed[p+name][0, 0, n-1], value[0, i].numpy(),
                                                   rtol=0, atol=1e-11)

    def test_no_future_untrained_head_excluded(self):
        m = train.net.Reader('no_future', dim=5).double()
        cache = train.forecast(m, torch.randn(1, 9, 4, 2, 2, 5, dtype=torch.double),
                               torch.randn(1, 3, 9, 12, dtype=torch.double))
        self.assertNotIn('future', cache)
