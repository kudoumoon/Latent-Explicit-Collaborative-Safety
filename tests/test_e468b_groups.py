import json
import unittest

import numpy as np
import torch

from experiments.E4_68A_relation import intervene, relation
from experiments.E4_68B_value import groups as b, learn


class Groups(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6802)
        self.x = torch.randn(2, 9, 4, 2, 2, 8, dtype=torch.double)
        self.g = torch.randn(2, 3, 9, 12, dtype=torch.double)
        self.g[1, ..., -2:] = self.g[0, ..., -2:]
        self.mask = np.isin(np.arange(9), [2, 4, 5])
        self.model = relation.Reader(dim=8).double().eval()

    def test_all_subsets_and_matching(self):
        original = self.x.clone()
        observed = []
        model = self.model
        observe = model.observe

        def record(x, g):
            observed.append(x.clone())
            torch.testing.assert_close(g, self.g.repeat(len(x)//2, 1, 1, 1))
            return observe(x, g)

        model.observe = record
        z, arms, top, info = b.evaluate(model, self.x, self.g, self.mask)
        raw = torch.cat(observed[1:]).view(-1, *original.shape)
        self.assertEqual(len(z), 16)
        for subset in range(8):
            expected = original.clone()
            for bit, pos in enumerate((2, 4, 5)):
                if subset & (1 << bit):
                    expected[:, pos] = original.flip(0)[:, pos]
            self.assertTrue(torch.equal(raw[subset], expected))
        np.testing.assert_array_equal(z[7], arms['support'])
        self.assertTrue(torch.equal(raw[9], original.flip(0)))
        for l in range(2):
            expected = original.clone()
            expected[:, self.mask, ..., l, :] = original.flip(0)[:, self.mask, ..., l, :]
            self.assertTrue(torch.equal(raw[10+l], expected))
        for n in (1, 2):
            for d in (0, 1):
                expected = original[d].clone()
                expected[top[d, :n]] = original[1-d, top[d, :n]]
                self.assertTrue(torch.equal(raw[11+n, d], expected))
        displacement = (raw[-2:]-original).flatten(3).norm(dim=-1)
        np.testing.assert_allclose(displacement.norm(dim=2).numpy(), info['step'])
        np.testing.assert_array_equal(displacement[0, 0].numpy() > 0, self.mask)
        control = np.flatnonzero(displacement[1, 0].numpy() > 0)
        self.assertEqual(len(control), 3)
        self.assertFalse(self.mask[control].any())
        self.assertTrue(torch.equal(self.x, original))

    @torch.no_grad()
    def test_agrees_with_a_and_set_prior(self):
        for model in (self.model, learn.Reader('set', dim=8).double().eval()):
            g = self.g[:, :2]
            z, arms, top, _ = b.evaluate(model, self.x, g, self.mask)
            base, site = b.prior(model, self.x, g)
            np.testing.assert_allclose(z[0], base, atol=1.e-12)
            np.testing.assert_array_equal(top[:, 0], site[:, -1].argmax(1))
            # A used the dangerous prior for BOTH directions of its top intervention.
            old, _ = intervene.variants(self.x.numpy(), g.numpy(), site[0, -1],
                                        self.mask, self.mask)
            for now, then in (('support', 'all_support'), ('whole', 'H')):
                prior, _ = b.prior(model, torch.from_numpy(old[then][0].copy()), g)
                np.testing.assert_allclose(arms[now], prior, atol=1.e-12)
            z2, other, top2, _ = b.evaluate(model, self.x, g, ~self.mask)
            np.testing.assert_array_equal(top2, top)
            np.testing.assert_allclose(z2[0], base, atol=1.e-12)
            for key in ('top1', 'top2', 'whole'):
                np.testing.assert_allclose(arms[key], other[key], atol=1.e-12)
            np.testing.assert_allclose(arms['other'], other['support'], atol=1.e-12)

    def test_control_unavailable(self):
        for mask, x, reason in ((~self.mask, self.x, 'size'),
                                (self.mask, self.x[[0, 0]], 'zero_distance')):
            rows, details, z = b.pair_rows(dict(pair=7), self.model, x, self.g,
                                          np.arange(9), mask.astype(int))
            self.assertEqual(len(z), (1 << int(mask.sum()))+6)
            self.assertEqual(len(details), 2*mask.sum())
            self.assertEqual(rows[0]['match_status'], reason)
            self.assertIsNone(rows[0]['equal_support_after'])
            report = b.summarize(rows)
            self.assertEqual(report['arms']['equal_control']['n'], 0)
            self.assertEqual(report['arms']['other']['n'], 1)
            json.dumps(report, allow_nan=False)

    def test_exact_marginals_and_nonmonotone_threshold(self):
        # Both are needed to cross. The second site adds the same value in both orders.
        delta = np.array([0., .3, .8, 1.1])
        stats, values = b.coalition(delta, (delta >= 1).astype(int), 2)
        self.assertEqual((stats['min_cross'], stats['indispensable']), (2, 2))
        np.testing.assert_allclose([v['shapley'] for v in values], [.3, .8])
        self.assertEqual(stats['disjoint'], 0)
        # Either works in isolation, yet exchanging both cancels the crossing.
        delta = np.array([0., 2., 1., .4])
        stats, values = b.coalition(delta, (delta >= 1).astype(int), 2)
        self.assertEqual((stats['min_cross'], stats['indispensable']), (1, 0))
        self.assertEqual((stats['disjoint'], stats['winning_sets']), (1, 2))
        np.testing.assert_allclose([v['shapley'] for v in values], [.7, -.3])
        # Overlap alone does not imply a single indispensable site.
        delta = b.subsets(3).sum(1)
        stats, _ = b.coalition(delta, (delta >= 2).astype(int), 3)
        self.assertEqual((stats['disjoint'], stats['indispensable']), (0, 0))

    def test_direction_and_threshold(self):
        z = np.array([[[.5], [-.5]], [[0.], [0.]], [[-.1], [.1]]])
        for d, expected in enumerate(([0, 0, 1], [0, 1, 1])):
            delta, crossing = b.effects(z, d)
            np.testing.assert_array_equal(crossing, expected)
            np.testing.assert_allclose(delta, [0., .5, .6])
        for d in range(2):
            _, crossing = b.effects(z[::-1], d)
            self.assertEqual(crossing[-1], -1)

    def test_movement_and_nonfinite(self):
        self.g[1, 1, 2, -1] += 1
        with self.assertRaisesRegex(ValueError, 'alignment'):
            b.evaluate(self.model, self.x, self.g, self.mask)
        self.x[0, 1, 1, 0, 0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            b.evaluate(self.model, self.x, self.g[:, :1], self.mask)
