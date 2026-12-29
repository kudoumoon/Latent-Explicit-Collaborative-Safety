import unittest
from importlib.util import find_spec

from wms.history_mix import apply_rows, delta_rows


@unittest.skipUnless(find_spec('torch'), 'requires server PyTorch')
class HistoryMix(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        generator = torch.Generator().manual_seed(438)
        self.q, self.k, self.v = [torch.randn((2, 3, r, 7), generator=generator).bfloat16()
                                  for r in (20, 14, 5)]
        self.native = torch.randn((2, 20, 21), generator=generator).bfloat16()

    def test_independent_full_distribution_and_head_order(self):
        torch = self.t
        ids = [[0], [1, 3], [0, 2, 4], list(range(5))]
        for mode in ('uniform', 'qk'):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                result, record = apply_rows(self.native, self.q, self.k, self.v, 2,
                                            list(zip(range(2, 6), ids)), mode)
            self.assertEqual(record['targets'], 4)
            self.assertTrue(torch.equal(result[:, :2], self.native[:, :2]))
            self.assertTrue(torch.equal(result[:, 6:], self.native[:, 6:]))
            for i, sources in enumerate(ids, 2):
                for b in range(2):
                    for h in range(3):
                        scores = self.k[b, h].double() @ self.q[b, h, i].double()/7**.5
                        p = scores.softmax(0)
                        expected = p.clone()
                        expected[2:7] /= 2
                        w = p[[2+s for s in sources]]
                        if mode == 'uniform':
                            w.fill_(1.)
                        expected[[2+s for s in sources]] += w/w.sum()*p[2:7].sum()/2
                        self.assertAlmostEqual(expected.sum().item(), 1., 13)
                        row = self.native[b, i].view(3, 7)[h]
                        ref = row.double()+(expected-p)[2:7] @ self.v[b, h].double()
                        self.assertTrue(torch.equal(result[b, i].view(3, 7)[h], ref.bfloat16()))

    def test_empty_and_zero_unchanged(self):
        for pairs, zero in (([], False), ([(2, [0, 1])], True)):
            result, audit = apply_rows(self.native, self.q, self.k, self.v, 2, pairs,
                                       'qk', zero=zero)
            self.assertIs(result, self.native)
            self.assertEqual(audit['targets'], len(pairs))

    def test_mass_includes_text_current_and_padding(self):
        torch = self.t
        choice = [[0] if i % 2 == 0 else [1, 2] for i in range(20)]
        a, m, _ = delta_rows(self.q, self.k, self.v, 2, choice, 'qk', 16)
        b, _, _ = delta_rows(self.q, self.k, self.v, 2, choice, 'uniform', 4)
        expected = (self.q.double() @ self.k.double().transpose(2, 3)/7**.5).softmax(-1)
        torch.testing.assert_close(m.double(), expected[..., 2:7].sum(-1), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a[:, :, ::2], b[:, :, ::2])
        self.assertGreater(float((a-b).abs().sum()), 1e-4)
        c, _, _ = delta_rows(self.q, self.k, self.v, 2, [list(range(5))]*20, 'qk')
        self.assertLess(float(c.abs().max()), 2e-6)

    def test_invalid_attention(self):
        for pairs in ([(20, [1])], [(1, [5])], [(2, [0]), (2, [3])], [(0, [3, 3])]):
            with self.assertRaises(ValueError):
                apply_rows(self.native, self.q, self.k, self.v, 2, pairs, 'qk')
