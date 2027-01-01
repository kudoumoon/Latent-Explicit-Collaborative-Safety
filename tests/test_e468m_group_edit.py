import unittest

import numpy as np

from experiments.E4_68M_relations import group_edit as ge


class Scope(unittest.TestCase):
    def test_disjoint_proposal(self):
        a, b, c = np.array([(i, j, k) for i in range(2) for j in range(i+1)
                            for k in range(2)], bool).T
        val = ge.supplement(a, b, c)
        np.testing.assert_array_equal(val & ~b, c & ~a)
        self.assertFalse((val & a & ~b).any())

    def test_exchange_axes(self):
        fields = [np.ones(s) for s in [(3,), (3,), (3, 3, 3), (3, 3), (2, 3, 3),
                                      (2, 3, 3), (3,)]]
        flag = np.array([True, False, True])
        out = ge.exchange(fields, [v*2 for v in fields], flag)
        self.assertTrue((out[2][:, 1] == 1).all())
        self.assertTrue((out[4][:, 2] == 2).all())
        self.assertEqual(out[-1].tolist(), [2, 1, 2])

    def test_rebuild_after_deletion(self):
        n = 52
        bits = np.arange(n) < 3
        payload = (np.arange(n), np.ones(n), np.zeros((3, n, 3)), np.ones((3, n)),
                   np.ones((2, n, 3)), np.ones((2, n, 3)), bits)
        xyz = np.zeros((n, 3))
        _, picks = ge.rows(xyz, payload, bits)
        self.assertEqual(picks.tolist(), [2])
        _, picks = ge.rows(xyz, payload, np.arange(n) != 1)
        self.assertEqual(picks.tolist(), [0, 2])
        x, picks = ge.rows(xyz, payload, ~bits)
        self.assertEqual(ge.score(x, picks, None, 'peak'), (0., -1))
        first = next(ge.trials(xyz, payload, np.arange(n) != 1,
                               np.random.default_rng(51), bits))
        self.assertEqual(first[-1][:2], [2, 2])
