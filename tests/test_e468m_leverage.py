import itertools
import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_68M_relations.leverage import best


class TestSourceEdits(unittest.TestCase):
    def test_against_exhaustive(self):
        rng = np.random.default_rng(68829)
        for n in (1, 2, 4, 5, 8, 13):
            for k in (1, 4):
                for tied in (False, True):
                    p = rng.random((3, n))
                    if tied:
                        p = np.round(p, 1)
                    w, b = rng.random(3)*6, rng.normal(size=3)
                    def score(removed):
                        q = p.copy()
                        q[:, list(removed)] = 0.
                        return expit(w*q.max(1)+b).mean()
                    value, choice = best(p, w, b, k)
                    self.assertAlmostEqual(value, score(choice), places=13)
                    self.assertAlmostEqual(value, min(map(score, itertools.combinations(
                        range(n), min(k, n)))), places=13)

    def test_reject_negative_weight(self):
        with self.assertRaises(ValueError):
            best(np.ones((3, 1)), -np.ones(3), np.zeros(3), 1)
