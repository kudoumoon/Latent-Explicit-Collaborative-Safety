import unittest
from types import SimpleNamespace

import numpy as np

from experiments.E4_68K_relations.ledger import decompose
from experiments.E4_68L_evidence import trace as t


class Trace(unittest.TestCase):
    def test_last_only(self):
        x = np.arange(2*2*5*t.f.N).reshape(1, 2, 2, -1)
        fields = dict(site=x, vote=x+1, pair=x+2)
        ids = np.array([0, 4])
        for mode in t.EDITS:
            other = t.replace(fields, ids, mode)
            for key, z in fields.items():
                expected = z.copy()
                if mode == 'joint' or (key == 'site') == (mode == 'site'):
                    for i in ids:
                        expected[..., 4*t.f.N+i] = z[:, ::-1, :, 4*t.f.N+i]
                np.testing.assert_array_equal(other[key], expected)
        with self.assertRaisesRegex(ValueError, 'frame-48'):
            t.replace(fields, np.array([-1]), 'joint')

    def test_local(self):
        rng = np.random.default_rng(7)
        s, v, p, m, valid = rng.random((5, 19))
        lift, beta = rng.random((4, 19)), rng.normal(size=(4, 4))
        lift[1] = 0
        ref = decompose(s, v, p, m, valid, lift, beta, np.array([0, 1]))
        fields = {k: x[None, None, None] for k, x in dict(site=s, vote=v, pair=p).items()}
        event, local, q, w = t.read(fields, lift[None, None], m, valid, np.array([[2, -1]]), beta[None])
        np.testing.assert_allclose(local, np.sum(ref['local_total']))
        np.testing.assert_array_equal(w[..., 1, :], 0.)
        mu = (q*v).sum()
        np.testing.assert_allclose(event, 2*mu-(q*(v-mu)**2).sum())

    def test_threshold_and_paths(self):
        g = np.full((3, 2, 1), .6)
        k = np.full_like(g, .4)
        delta = np.full((2, 1), -1.)
        guard = np.array([[True], [False]])
        beta = np.zeros((3, 3))
        result = t.paths(g, k, g*.5, 1-k, delta, guard, beta)
        self.assertFalse(result['i8']['warning'].any())
        self.assertTrue(result['k2']['original'][:, 0].all())
        self.assertFalse(result['k2']['eligible'][:, 0].any())
        self.assertTrue(result['k2']['add'][:, 1].all())
        self.assertTrue(result['both']['add'].all())
        g[0] = .1
        p = t.policy(g, k, delta, guard, beta)
        self.assertNotAlmostEqual(p['i8'][-1, 0, 0], p['i8'][:3, 0, 0].mean())

    def test_effect(self):
        x = np.array([[[.2, .1], [-.4, -.2]]])
        np.testing.assert_allclose(t.effect(x, False), [.6])
        np.testing.assert_allclose(t.effect(x, True), [.3])
        stats = t.describe(np.array([[1.], [1.], [-1.]]), [1, 1, 2])
        self.assertEqual(stats['macro'], [0.])

    def test_pair_reconstruction(self):
        n = t.f.N*5
        rng = np.random.default_rng(4)
        size = (2, 2)
        fields = [dict(site=rng.random((*size, n)), vote=rng.random((*size, n)),
                       pair=rng.random((*size, n)), risk=rng.random(size)) for _ in t.SEEDS]
        ledger = SimpleNamespace(fields=fields, rows={0:0, 1:1},
                                 edge=dict(lift=rng.random((*size, 4, n)), mass=rng.random((2, n))),
                                 public=dict(valid=np.ones((2, n), bool)),
                                 state=dict(paid=(np.zeros((*size, 1)),)*2),
                                 pred=dict(fixed=np.full((3, *size), .5),
                                           frozen=np.full((3, *size), .75)))
        params = (np.ones((3, 2)), np.zeros((3, 17)), np.ones((3, 1)), np.ones((3, 3)))
        case = (0, 0, 1, 0, [1], {'true':np.array([5, 8])}, *[np.ones(n)]*3)
        rows = list(t.pair(ledger, params, np.zeros(size), np.zeros(size, bool), case))
        self.assertEqual(len(rows), 3)
        for r in rows:
            np.testing.assert_array_equal(r['drops']['k2'], 0.)
            self.assertTrue(np.any(r['drops']['event'] != 0))


if __name__ == '__main__':
    unittest.main()
