"""Synthetic identities only. This suite cannot load a real E4.48 sample."""
import unittest

import numpy as np

from experiments.E4_38_reread.routes import CELL
from experiments.E4_48_read_value.relations import (A2, COLUMNS, MODELS, addresses, alpha,
                                                       centered, coordinates, features,
                                                       source_gram)


class TestRelations(unittest.TestCase):
    def setUp(self):
        self.pairs = [[CELL+3*i+52*i, [i, i+1, 2*CELL+i*52+2]] for i in range(7)]
        self.rng = np.random.default_rng(448)

    def test_centered_by_direct_sum(self):
        for n in (4, 7, 26):
            x = self.rng.normal(size=(n, 11))
            k = x @ x.T
            r = [sum(k[i, j] for j in range(n) if j != i) for i in range(n)]
            a = np.zeros_like(k)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        a[i, j] = k[i, j]-(r[i]+r[j])/(n-2)+sum(r)/((n-1)*(n-2))
            u = centered(x)
            np.testing.assert_allclose(a/np.linalg.norm(a), u, atol=1e-13)
            np.testing.assert_allclose(u.sum(1), 0., atol=1e-13)
            self.assertAlmostEqual(alpha(u, centered(x+1.3)), 1.)
            self.assertAlmostEqual(alpha(u, centered(x*2)), 1.)

    def test_sparse_mean_and_shift(self):
        q, src, shifted, lengths = addresses(self.pairs)
        x = self.rng.normal(size=(4*CELL, 10))
        ref = centered([x[v].mean(axis=0) for _, v in self.pairs])
        np.testing.assert_allclose(ref, source_gram(x, src, lengths), atol=1e-13)
        self.assertTrue(np.all(shifted == src+26))
        self.assertEqual(len(q), len(self.pairs))
        self.assertLess(coordinates(self.pairs)[1], 1e-12)
        mixed = self.pairs+[[CELL+1020, [30]]]
        with self.assertRaisesRegex(ValueError, "translation"):
            addresses(mixed)

    def test_degenerate_and_absent(self):
        for x in (np.zeros((5, 4)), np.ones((3, 10)), np.full((5, 2), np.nan)):
            with self.assertRaises(ValueError):
                centered(x)
        self.assertIsNone(features("left", [], {"targets": 0}, *([None]*6)))
        with self.assertRaisesRegex(ValueError, "probe schema"):
            features("left", [], {"targets": 0, "mass": 0}, *([None]*6))

    def test_strict_feature_isolation(self):
        p = dict(targets=len(self.pairs), mass=.44, rounded_rms=.001)
        args = [self.rng.normal(size=(n, 5)) for n in (4*CELL, 4*CELL, 4*CELL,
                                                       CELL, 4*CELL, 4*CELL)]
        row, check = features("left", self.pairs, p, *args)
        self.assertEqual(set(row), set(COLUMNS))
        self.assertTrue(set(MODELS["M"]) == set(A2) | {"hidden"})
        self.assertLess(check, 1e-12)
        args[-1] *= -1
        other, _ = features("left", self.pairs, p, *args)
        self.assertEqual([k for k in row if row[k] != other[k]], ["z_clean"])
        with self.assertRaisesRegex(ValueError, "probe schema"):
            features("left", self.pairs, dict(p, bit=1), *args)
