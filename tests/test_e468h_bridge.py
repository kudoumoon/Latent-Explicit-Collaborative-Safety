import unittest

import numpy as np

from experiments.E4_68H_relations.bridge import choose, extract, MODES, pool_union


class MixedRetrieval(unittest.TestCase):
    def test_reference_union_with_overlap(self):
        ids = np.tile([0, 1, 2, 3, 0, 3, 4, 1], (39, 1))
        bank = np.zeros((39, 34, 6), bool)
        bank[0, :4, [0, 2, 4, 5]] = np.eye(4, dtype=bool)
        self.assertTrue(np.array_equal(pool_union(bank, ids), bank[:, :, :5].any(-1)))
        ids[0, 2] = ids[0, 1]
        with self.assertRaises(ValueError):
            pool_union(bank, ids)

    def test_repeated_proposal(self):
        ids = np.tile([0, 1, 2, 3, 0, 3, 4, 1], (39, 1))
        pending = np.zeros((39, 34), bool)
        p = np.zeros((39, 34, 8))
        p[:, 0, 6] = 1.
        p[:, 1, 2] = .5
        pending[:, 1] = True
        values = np.tile(ids[:, None], (1, 34, 1))
        for mode in MODES:
            sel = choose(mode, ids, p, pending)
            got = extract(values, sel)
            self.assertEqual(got.shape, (39, 34, 4))
            self.assertTrue((np.diff(np.sort(got, 2), axis=2) > 0).all())
            self.assertTrue(np.array_equal(got[:, 2], np.take_along_axis(ids, sel, 1)))
        self.assertEqual(choose('forecast', ids, p, pending)[0, 1], 6)
        self.assertEqual(choose('silent', ids, p, pending)[0, 1], 2)
        self.assertEqual(choose('first_point', ids, p, pending)[0].tolist(), [0, 5, 6, 7])
