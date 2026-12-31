import unittest

import numpy as np
from scipy.special import softmax

from experiments.E4_68M_relations import factor_score as fs


class TestSeparate(unittest.TestCase):
    def test_score_identity(self):
        raw = np.random.default_rng(42).normal(size=(8, 7))
        raw[:, 0] = 0.
        m = np.eye(7, dtype=bool)[[0, 1, 2, 3, 4, 5, 6, 4]]
        m[7, 5] = True
        values = fs.split(raw, m)
        self.assertTrue((values['competition'] >= 0).all())
        np.testing.assert_allclose(values['competition']+values['within'],
                                   -np.log((softmax(raw, axis=-1)*m).sum(-1)), atol=1.e-12)
        m[1, 5] = True
        with self.assertRaises(ValueError):
            fs.split(raw, m)

    def test_alternative_moves_only_penalty(self):
        m = np.array([[0, 0, 0, 0, 1, 0, 0]], bool)
        raw = np.zeros((1, 7))
        a = fs.split(raw, m)
        raw[0, 2] = 88.
        b = fs.split(raw, m)
        np.testing.assert_array_equal(a['within'], b['within'])
        self.assertLess(a['competition'][0], b['competition'][0])
