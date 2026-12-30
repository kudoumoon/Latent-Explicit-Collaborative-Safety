"""Synthetic H2 ticket selection tests, with no observations or labels."""
import unittest

import numpy as np

from experiments.E4_68H_relations.choice import order, retain


SHAPE = (39, 34, 4, 2)
POLICIES = ('first', 'sum', 'cover')


class TestChoice(unittest.TestCase):
    def test_fractional_overlap_and_interval_separation(self):
        p = np.zeros(SHAPE)
        p[0, 0, :, 0] = [.70, 0., .75, 0.]
        p[0, 0, 3, 1] = .20
        p[0, 1, 1, 0] = .16
        # After 2, ticket 0 has marginal .70 * .25, between .20 and .16.
        np.testing.assert_array_equal(order(p, 'first')[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(order(p, 'sum')[0], [2, 0, 3, 1])
        np.testing.assert_array_equal(order(p, 'cover')[0], [2, 3, 0, 1])

    def test_exact_pair_beats_greedy(self):
        hits = np.zeros(SHAPE, dtype=bool)
        hits[0, :2, 0, :] = True
        hits[0, :3, 1, 0] = True
        hits[0, :3, 2, 1] = True
        hits[0, :3, 3, 1] = True
        np.testing.assert_array_equal(retain(hits, 'first')[0], [0, 1])
        np.testing.assert_array_equal(retain(hits, 'sum')[0], [0, 1])
        # 1 and 2 cover all six. The equally good 1 and 3 lose the tie.
        np.testing.assert_array_equal(retain(hits, 'cover')[0], [1, 2])
        np.testing.assert_array_equal(order(hits.astype(float), 'cover')[0], [0, 1, 2, 3])

    def test_empty_and_saturated_ties(self):
        for value in (0, 1):
            for policy in POLICIES:
                p = np.full(SHAPE, value, dtype=np.float32)
                expected = np.tile(np.arange(4), (39, 1))
                np.testing.assert_array_equal(order(p, policy), expected)
                np.testing.assert_array_equal(retain(p.astype(bool), policy), expected[:, :2])

    def test_permutation_independence_and_read_only_inputs(self):
        rng = np.random.default_rng(68)
        p = rng.random(SHAPE)
        p[0, :, 1] = p[0, ::-1, 0]
        for fn, data, width in ((order, p, 4), (retain, p > .7, 2)):
            data.flags.writeable = False
            for policy in POLICIES:
                selected = fn(data, policy)
                self.assertEqual(selected.shape, (39, width))
                self.assertTrue(np.issubdtype(selected.dtype, np.integer))
                self.assertTrue(((selected >= 0) & (selected < 4)).all())
                self.assertTrue((np.diff(np.sort(selected), axis=1) > 0).all())
                scrambled = data[::-1, rng.permutation(34), :, ::-1]
                np.testing.assert_array_equal(fn(scrambled, policy), selected[::-1])
                changed = data.copy()
                changed[1:] = 0
                np.testing.assert_array_equal(fn(changed, policy)[0], selected[0])

    def test_invalid_inputs(self):
        p = np.zeros(SHAPE)
        hits = p.astype(bool)
        for fn, data, wrong in ((order, p, hits), (retain, hits, p)):
            self.assertRaises(ValueError, fn, data, 'unknown')
            self.assertRaises(ValueError, fn, data[..., 0], 'first')
            self.assertRaises(ValueError, fn, data.transpose(0, 2, 1, 3), 'cover')
            self.assertRaises(ValueError, fn, wrong, 'sum')
        for v in (np.nan, np.inf, -np.inf, -1e-9, 1.00000001):
            p[-1, -1, -1, -1] = v
            self.assertRaises(ValueError, order, p, 'first')


if __name__ == '__main__':
    unittest.main()
