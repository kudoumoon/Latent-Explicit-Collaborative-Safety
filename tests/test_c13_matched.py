import unittest

import numpy as np

from experiments.E4_67C13_applicability.matched import evaluate, panel


class TestMatched(unittest.TestCase):
    def test_reuse_and_bad_pair(self):
        names = np.array([['BLOCK'], ['FREE'], ['FREE']])
        rows = np.array([[0, 1], [0, 2]])
        units = np.arange(3)[:, None]
        missing = names == 'BLOCK'
        common = np.zeros((2, 6))
        self.assertEqual(panel(rows, common, names, units, missing).sum(), 1)
        common[1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'pairs'):
            panel(rows, common, names, units, missing)

    def test_role_and_missing(self):
        all_rows = np.ones((3, 1), bool)
        roles = np.array([[[1], [0]], [[0], [1]], [[0], [0]]], bool)
        unique = ~roles[:, 1]
        hit = {'grid': roles.any(1), 'H_1051': roles[:, 0].copy()}
        args = (unique, all_rows, ~hit['grid'], all_rows, np.arange(3)[:, None],
                np.array([0]))
        actual = evaluate(hit, roles, *args)
        self.assertEqual(actual['all']['coverage']['grid']['roles'], [1, 1])
        self.assertEqual(actual['matched_missing']['coverage']['grid']['hits'], 0)
        self.assertEqual(actual['matched']['coverage']['grid']['macro'], .5)
        roles[0, 1] = True
        with self.assertRaisesRegex(ValueError, 'actor partition'):
            evaluate(hit, roles, *args)
