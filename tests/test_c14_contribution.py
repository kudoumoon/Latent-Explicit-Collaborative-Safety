"""C14-B synthetic fixtures. No trained weights or benchmark input."""
import unittest

import numpy as np

from experiments.E4_67C13_applicability import content
from experiments.E4_67C14_relations import contribution as c


class TestContribution(unittest.TestCase):
    def test_sorted_donors_in_interleaved_groups(self):
        groups = np.array([[5, 2, 0], [4, 1, 3]])
        np.testing.assert_array_equal(c.donor_order(groups),
                                      [[2, 3, 5, 4, 1, 0], [5, 4, 0, 1, 3, 2]])
        with self.assertRaises(ValueError):
            c.donor_order(np.array([[5, 2, 0], [4, 1, 2]]))

    def test_repeated_reads_at_different_weights(self):
        probes = np.full((2, 4, 9, 12), -1, dtype=np.int32)
        probes[0, (0, 1, 3), (2, 2, 7), 0] = 10
        probes[0, 1, 5, 6] = 6*c.CELLS + 4
        code = np.zeros((2, 12, 30, 52, 16))
        code[:, 0, 0, 10, 1] = [6., -3.]
        code[:, 6, 0, 4, 3] = [24., 12.]
        beta = np.zeros((4, 2, 9, 2, 16))
        beta[:, 0, 2, 0, 1] = 3.
        beta[:, 1, 7, 0, 1] = -2.
        beta[:, 0, 5, 1, 3] = [1., 2., 3., 4.]
        address, count, terms = c.contributions(probes, code, beta)
        np.testing.assert_array_equal(address[0, :3], [10, 6*c.CELLS+4, -1])
        np.testing.assert_array_equal(count[0, :3], [3, 1, 0])
        np.testing.assert_array_equal(terms[:, 0, :2], [[2, 2], [-1, 2], [2, 6], [-1, 4]])
        self.assertFalse(terms[:, count == 0].any())
        self.assertTrue((address[1] == -1).all())
        probes[1, 0, 0, 1] = 7  # a slot-zero address in slot one
        with self.assertRaises(ValueError):
            c.contributions(probes, code, beta)

    def test_against_direct_c13_pool_and_partial_replacement(self):
        rng = np.random.default_rng(493)
        rays = content.addresses(np.array([[215., 0., 311.5], [0., 215., 179.5], [0., 0., 1.]]),
                                 np.tile(np.eye(4), (49, 1, 1)), np.arange(49)/24.,
                                 [[.4, 0., .9], [0., 0., 0.]])
        grid = c.probe_ids(rays)
        self.assertTrue((grid == -1).any())
        weights = rng.normal(size=(4, 589))
        scaling = rng.normal(size=(4, 2, 576))
        scaling[:, 1, ::7] = 0.
        coeff = [c.coefficients(w, s) for w, s in zip(weights, scaling)]
        beta, offset = map(np.stack, zip(*coeff))

        def direct(code):
            pooled = content._query(rays, dict(a=code[0], b=code[1]))
            return np.stack([((pooled['ab'[m % 2]]-s[0])*s[1]) @ w[-576:]
                             for m, (w, s) in enumerate(zip(weights, scaling))])

        codes = rng.normal(size=(3, 2, 12, 30, 52, 16))
        part = np.stack([direct(x) for x in codes], axis=1)
        data = [c.contributions(grid, x, beta) for x in codes]
        terms = np.stack([z for _, _, z in data], axis=1)
        probes = np.stack([grid]*3)
        donors = c.donor_order(np.array([[0, 1, 2]]))
        common = rng.normal(size=part.shape)
        scores = np.stack([common+part, common+part[:, [1, 2, 0]], common+part[:, [2, 0, 1]]], 1)
        delta, errors = c.exchange(probes, terms, donors, offset, part, scores)
        self.assertLess(max(errors.values()), 1.e-10)
        selected = np.arange(12*c.CELLS) % 3 == 1
        hybrid = np.where(selected.reshape(1, 12, 30, 52, 1), codes[1], codes[0])
        ids, counts, _ = data[0]
        pick = (counts > 0) & selected[ids]
        np.testing.assert_allclose((delta[:, 0, 0]*pick).sum(-1), direct(hybrid)-part[:, 0],
                                   rtol=0, atol=1.e-10)
        with self.assertRaisesRegex(ValueError, 'donor logit'):
            c.exchange(probes, terms, donors[::-1], offset, part, scores)
        with self.assertRaisesRegex(ValueError, 'component'):
            c.exchange(probes, terms, donors, offset+1., part, scores)
        probes[0, 0, 0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'probe mismatch'):
            c.exchange(probes, terms, donors, offset, part, scores)


if __name__ == '__main__':
    unittest.main()
