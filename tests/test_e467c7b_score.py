import unittest
import numpy as np

from experiments.E4_67C7B_residual.score import (
    close, contrast, cross, direction, evidence, summary, table)


class TestEvidence(unittest.TestCase):
    def test_reversal(self):
        s = np.array([0., 0., -np.inf])
        r = evidence(s, np.array([2., 0., 0.]), -1., np.array([True, False, False]),
                     np.array([1, 1, 0]))
        self.assertGreater(r['only'], 0)
        close(r['without'], -1)
        close(r['only'], r['ctrl'])

    def test_exclusive(self):
        d = np.array([[[3., 1., 7.], [1., 3., 7.]]])
        x = np.array([True, False, False])
        y = np.array([False, True, False])
        close(direction(d, 0, 1, x, y), 2)
        close(direction(d+np.array([1., 2., 3.]), 0, 1, y, x), -2)

    def test_corroboration(self):
        m = np.full((2, 390), -1)
        m[0, 0], m[1, 4] = 4, 0
        s = np.zeros((2, 1170), bool)
        s[:, 0] = True
        s[1, 784] = True
        present, paired = cross(m, 3, s)
        self.assertEqual(present.sum(), 2)
        self.assertEqual(paired.sum(), 2)
        self.assertFalse(paired[0, 0])

    def test_aggregation(self):
        self.assertEqual(summary([1, 1, 2], [-1, -1, 1])['leave'], [-1, 1])
        r = table([['g', 's', 1, np.arange(27)]])
        self.assertAlmostEqual(r['avg']['total'], 13)
        self.assertAlmostEqual(r['axis']['diff']['total'], -26)
        self.assertIsNone(r['avg']['leave'])

    def test_change(self):
        x = np.zeros((24, 7, 2))
        x[:, 1, 0] = x[:, 2, 1] = 2
        x[:, 3, 1] = x[:, 4, 0] = 1
        a, b, c = contrast(x)
        close(a, 2)
        close(b, -1)
        close(c, 0)
