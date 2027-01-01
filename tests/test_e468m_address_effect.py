import itertools
import unittest

import numpy as np

from experiments.E4_68M_relations.address_effect import possible, score


class TestEffects(unittest.TestCase):
    def test_site_shared(self):
        sites = np.array([[0, 0], [1, 0]])
        table = np.array([[0, 1, 0], [1, 0, 1]], bool)
        values = possible(np.zeros((3, 2)), sites, np.ones((3, 1)), table,
                          lambda s: s.mean(1) > .5)
        self.assertEqual(values.tolist(), [[False, True], [True, False]])

    def test_exact_maxima(self):
        rng = np.random.default_rng(47)
        weights = rng.random((3, 4))
        table = rng.integers(2, size=(12, 3)).astype(bool)
        sites = np.array(list(itertools.product(range(3), range(4))))
        decide = lambda s: s.mean(1) >= .5
        base = rng.random((3, 3))*.4
        observed = possible(base, sites, weights, table, decide)
        brute = []
        for codes in itertools.product(range(3), repeat=4):
            peaks = base.copy()
            for (a, j), connect in zip(sites, table):
                if connect[codes[j]]:
                    peaks[:, a] = np.maximum(peaks[:, a], weights[:, j])
            brute.append(decide(peaks[None])[0])
        np.testing.assert_array_equal(observed, np.unique(brute, axis=0))

    def test_cannot_sum_conflicts(self):
        data = dict(ids=np.array([42]), fold=np.array([2]))
        truth = dict(data, y=np.ones((1, 2), bool), contact=np.zeros((1, 2), bool),
                     component=np.array([4]))
        fields = dict(data, minimum=~truth['y'], maximum=truth['y'], post=~truth['y'],
                      minimum_risk=np.zeros((1, 2)), maximum_risk=np.ones((1, 2)))
        patterns = {42: dict(columns=[0, 1], states=[[0, 0], [0, 1], [1, 0]])}
        r = score(fields, patterns, truth)
        self.assertEqual((r['individual'], r['shared_no_loss']), (2, 1))
