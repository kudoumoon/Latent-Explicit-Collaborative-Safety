import unittest
import numpy as np

from experiments.E4_68L_evidence import transfer as t


class Transfer(unittest.TestCase):
    def test_contrasts_exclude_other_parent_and_fixed(self):
        y = np.eye(3, dtype=bool)
        m = np.ones_like(y)
        m[:, 1] = False
        pairs = list(t.contrasts(np.vstack((y, ~m)), np.vstack((m, m))))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].shape, (3, 4))
        self.assertNotIn(1, pairs[0][-1])

    def test_protection_and_single_row_equivalence(self):
        x = np.ones((3, 3, 41)) * .1
        x[0, 0, 4] = .99
        for name in t.ARMS:
            beta = np.ones(t.design(x, x, name).shape[-1]) * -.1
            all_rows = t.infer(x, x, beta, name)
            one = t.infer(x[:1, :1], x[:1, :1], beta, name)
            self.assertAlmostEqual(one.item(), all_rows[0, 0])
            if name != 'overall':
                self.assertGreaterEqual(one.item(), .99)
        x[0, 1, 8] += .5
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            t.design(x, x, 'reply')
