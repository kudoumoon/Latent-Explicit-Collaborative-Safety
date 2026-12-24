import unittest

import numpy as np
import torch
from experiments.E4_67C4_safety.head import (
    coordinates, norm_pools, predict, design, normalized, HELD, fit_model)


def fixture():
    rng = np.random.default_rng(10)
    d = rng.integers(0, 6, (34, 8, 8))
    d[:, 0] = 0
    d[1] = 0
    labels = np.where(np.arange(34) % 2, 'FREE', 'BLOCK')
    pts = np.zeros((34, 8))
    pts[::2, [0, 1, 5]] = 1
    return dict(H=rng.normal(size=(8, 5)), G=rng.normal(size=(8, 4)), V=rng.normal(size=(8, 2)),
                d=d, cmd=rng.normal(size=(34, 4)), y=dict(labels=labels, count=pts))


class TestSafety(unittest.TestCase):
    def test_query_and_permutation(self):
        r = fixture()
        p = dict(cmd=np.ones(4), H=np.ones((5, 8)), G=np.zeros((4, 8)))
        logit, score = predict(p, r, r['d'], r['cmd'])
        self.assertTrue(np.isnan(logit[1]) and np.isneginf(score[1]).all())
        use = np.arange(34) != 1
        a, loc, _, _, width = coordinates(r['d'][use])
        v, _ = norm_pools(torch.from_numpy(score[use][a, loc]), a, width)
        np.testing.assert_allclose(v.numpy(), (logit-r['cmd'] @ p['cmd'])[use])
        order = np.arange(34)
        order[use] = order[use][::-1]
        other, s = predict(p, r, r['d'][order], r['cmd'][order])
        np.testing.assert_allclose(logit[order], other)
        np.testing.assert_array_equal(score[order], s)

    def test_partial_labels_and_holdout(self):
        r = fixture()
        d = design([r], [1], True)
        self.assertEqual(d['counts'][0], 33-len(HELD))
        self.assertAlmostEqual(float(d['we'].sum()), 1.)
        self.assertAlmostEqual(float(d['wr'].sum()), 1.)
        self.assertEqual(int((d['cell'][d['pos']] == 0).sum()), 0)
        for a in HELD:
            self.assertFalse(np.any(np.all(d['cmd'].numpy() == r['cmd'][a], axis=1)))

    def test_objectives(self):
        r = fixture()
        t = normalized([r], [1])
        d = design([r], [1], False)
        ix = torch.arange(8)
        for key in ('joint', 'risk', 'full', 'geometry', 'vae', 'shuffle', 'command'):
            model, loss = fit_model(key, t, d, (ix, ix.flip(0), torch.ones(8).double()/8))
            self.assertTrue(np.isfinite(loss).all())
            self.assertEqual(len(loss), 80)
            self.assertEqual('H' in model, key not in ('geometry', 'vae', 'command'))

    def test_common_mask(self):
        from experiments.E4_67C4_safety.score import comparison, summary
        s = np.eye(2)
        self.assertIsNone(comparison(0, 1, s > 0, s > 0, s))
        both = np.ones_like(s, bool)
        self.assertEqual(comparison(0, 1, s > 0, both, s), 1.)
        self.assertEqual(comparison(0, 1, s > 0, both, -s), 0.)
        rows = [dict(g=k, values=dict(joint=float(k), risk=0.)) for k in (0, 1, 1)]
        self.assertEqual(summary(rows)['methods']['risk']['leave'], [0., 1.])
