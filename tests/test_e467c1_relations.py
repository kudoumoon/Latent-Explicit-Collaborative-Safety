import unittest

import numpy as np

from experiments.E4_67C1_relations.run import center, fit, gram, ridge, weights, wrong_order


class RelationTest(unittest.TestCase):
    def test_wrong_order(self):
        group = np.array([1, 2, 1, 2, 3, 4])
        length = np.array([29]*4 + [45]*2)
        ix = wrong_order(group, length)
        self.assertTrue((group[ix] != group).all())
        np.testing.assert_array_equal(np.sort(ix), np.arange(6))
        np.testing.assert_array_equal(length[ix], length)

    def test_wrong_order_reject_dominant(self):
        with self.assertRaises(ValueError):
            wrong_order(np.array([1, 1, 2]), np.array([29]*3))

    def setUp(self):
        rng = np.random.default_rng(453)
        self.x = {k: rng.normal(size=(12, 7)) for k in 'C P Q P15 H G Z Last rgb0 rgb1'.split()}
        self.g = np.arange(12)
        self.tr = self.g < 8
        self.n = np.where(self.g % 2, 29, 45)

    def test_product(self):
        w = weights(self.g[self.tr])
        k = gram(self.x['P'], self.tr, w)*gram(self.x['C'], self.tr, w)
        out = center(k, self.tr, w)
        np.testing.assert_allclose(out @ w, 0, atol=1e-12)
        self.assertAlmostEqual(w @ np.diag(out[self.tr]), 1.)

    def test_formula(self):
        tr = self.tr
        w = weights(self.g[tr])
        cp = sum(gram(self.x[k], tr, w) for k in 'CP')/2
        reference = ridge(cp, self.x['H'], tr, w)
        preds = fit(self.x, self.g, self.n, tr, ~tr)
        np.testing.assert_allclose(preds['CP'], reference[~tr], atol=1e-11)
        self.assertFalse(np.allclose(preds['CP'], preds['wrongP']))

    def test_no_held_out_target(self):
        out = fit(self.x, self.g, self.n, self.tr, ~self.tr)
        self.x['H'][~self.tr] += 1e5
        other = fit(self.x, self.g, self.n, self.tr, ~self.tr)
        for key in other:
            np.testing.assert_array_equal(out[key], other[key])

    def test_no_other_dev_example(self):
        out = fit(self.x, self.g, self.n, self.tr, ~self.tr)
        self.x['P'][-1] += 1e6
        other = fit(self.x, self.g, self.n, self.tr, ~self.tr)
        for key in other:
            np.testing.assert_allclose(out[key][:-1], other[key][:-1])

    def test_leak(self):
        self.g[-1] = 1
        with self.assertRaises(ValueError):
            fit(self.x, self.g, self.n, self.tr, ~self.tr)

    def test_interaction_control(self):
        from experiments.E4_67C1_relations.controls import maps
        tr = self.tr
        w = weights(self.g[tr])
        c, p, g = [gram(self.x[k], tr, w) for k in ('C', 'P', 'G')]
        k = maps(c, p, g, p, tr, w)
        for name in ('interactionWrong', 'allWrong'):
            np.testing.assert_array_equal(k['aligned'], k[name])
        np.testing.assert_allclose(k['scaled']*3, k['CP']*2)
        np.testing.assert_allclose(k['identity'] @ w, 0, atol=1e-12)
