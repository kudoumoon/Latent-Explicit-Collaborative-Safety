import unittest
import numpy as np
import torch

from experiments.E4_68J_evidence.exchange import edit, match
from experiments.E4_68J_evidence.model import ARMS, Evidence


class Edited(unittest.TestCase):
    def test_direct_rebuild(self):
        torch.manual_seed(6801)
        s, v, a, b = torch.randn(4, 2, 3, 19, dtype=torch.float64)
        top = s.topk(4).indices
        for mode in ('replay', 'joint'):
            m = Evidence(ARMS[mode]).double()
            out = edit(m, s, v, a, b, top)
            for i in range(3):
                idx = top[:, i:i+1].expand(-1, 3, -1)
                ns = s.scatter(2, idx, a.gather(2, idx))
                nv = v.scatter(2, idx, b.gather(2, idx))
                for k, (cs, cv) in enumerate(((s, nv), (ns, v), (ns, nv)), 1):
                    torch.testing.assert_close(out[:, :, i, k], m.read(cs, cv) - m.read(s, v),
                                               rtol=1e-10, atol=1e-10)

    def test_same_time_no_overlap(self):
        ids = np.array([[[1, 3, 10, 12]]])
        v = np.ones((1, 16), bool)
        alt = match(ids, np.zeros((1, 1, 16)), v, np.zeros_like(v, float), 8)
        self.assertEqual(len(set(alt.ravel()) | set(ids.ravel())), 8)
        np.testing.assert_equal(ids//8, alt//8)
