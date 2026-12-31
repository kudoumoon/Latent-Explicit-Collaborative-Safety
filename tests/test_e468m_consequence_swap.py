import unittest

import numpy as np

from experiments.E4_68M_relations import consequence_swap as s


class Edits(unittest.TestCase):
    def test_addition_order(self):
        g = np.random.default_rng(5).normal(size=(2, 1560, 3))
        h = g[:, ::-1]
        actor = np.zeros((1, 1560), bool)
        actor[:, 4:11] = True
        x, y = np.array([0]), np.array([1])
        rows = dict(s.changes(dict(geometry=g, hidden=h), x, y, actor))
        np.testing.assert_allclose(rows['both'], (g+h)[y]-(g+h)[x], atol=1.e-12)
        for key in ('part_roll', 'part_mean'):
            self.assertFalse(rows[key][~actor].any())
            np.testing.assert_allclose(rows[key][actor].mean(0), rows['hidden'][actor].mean(0))

    def test_pair_accounting(self):
        z = np.array([[[.9, 1], [.4, 0]], [[.6, 1], [.8, 1]]])
        v = s.describe(z, z[:, ::-1], np.array([True, True]))
        self.assertEqual(v['lost'], [1, 0])
        self.assertEqual(v['gained'], [0, 1])
        self.assertEqual(v['flip'], 1)
        self.assertEqual(v['right'], 1)
        self.assertEqual(v['originally_both'], 1)
