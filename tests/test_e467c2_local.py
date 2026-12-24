import unittest
import numpy as np
from experiments.E4_67C2_local.geometry import bank_check, sweep, addresses, observe


def moves():
    m = np.zeros((34, 2))
    m[:, 1] = 1
    m[1] = 0
    m[6:20, 0] = .5
    m[20:, 0] = -.5
    return m


class LocalGeometry(unittest.TestCase):
    def test_edges(self):
        p = np.array([[0, .205, 0], [0, .206, 0], [.195, .9, 0], [0, .8, .496],
                      [.5, 1, 0], [0, .45, 0]])
        hits = list(sweep(p, moves()))
        self.assertEqual(hits[0].tolist(), [1, 5])
        self.assertEqual(len(hits[1]), 0)
        self.assertIn(4, hits[6])
        self.assertNotIn(4, hits[20])
        b = moves()
        b[20, 0] += .1
        with self.assertRaises(ValueError):
            bank_check(b)

    def test_rays(self):
        k = np.array([[430., 0, 415.5], [0, 430, 239.5], [0, 0, 1]])
        t = np.eye(4)[None]
        t[0, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        w, g = addresses(k, t, moves())
        self.assertEqual(g.shape[0], 390)
        self.assertTrue(w[0].any())
        self.assertFalse(w[1].any())
        self.assertTrue(np.array_equal(w[6].reshape(15, 26, 80)[:, ::-1],
                                       w[20].reshape(15, 26, 80)))
        d = np.ones((1, 480, 832))
        d[:, :32, :32] = 0
        raw, _ = observe(k, t, moves(), np.zeros(d.shape+(3,)), d)
        self.assertTrue(np.all(raw['hist'].sum(1) == 1))
        self.assertEqual(raw['hist'][0, 81], 1)
        self.assertTrue(raw['unique'][0].any())
        self.assertFalse(raw['count'][1].any())

    def test_oblique_command(self):
        bank_check(moves() @ np.array([[.6, .8], [-.8, .6]]))


class LocalReadout(unittest.TestCase):
    def test_scores(self):
        from experiments.E4_67C2_local.run import simplex, query, shift, cross, ridge
        x = np.random.default_rng(0).normal(size=(390, 82))
        self.assertTrue(np.array_equal(shift(shift(x)), x))
        p = simplex(x)
        self.assertTrue((p >= 0).all())
        w = np.r_[np.ones(300)/300, np.zeros(90)]
        ids = np.arange(20)
        y = ridge(cross(x, w, ids), ids, w, p[:300])
        self.assertEqual(y.shape, (90, 82))
        scores, loc = query(y, np.zeros((34, 90, 80)))
        self.assertTrue((scores == 0).all() and (loc == -1).all())

    def test_equal_groups(self):
        from experiments.E4_67C2_local.score import compare, rank
        rows = [dict(group=k, value=dict(CP=float(k), H=1.)) for k in (0, 1, 1)]
        result = compare(rows, ['CP', 'H'])['by_method']
        self.assertEqual(result['CP']['macro'], .5)
        self.assertEqual(result['H']['leave'], [-1., 0.])
        self.assertEqual(rank(0, 0), .5)
