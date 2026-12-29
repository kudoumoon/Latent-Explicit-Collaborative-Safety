import unittest

import numpy as np

from experiments.E4_67C23_relation import relation as rel


class Relation(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1023)
        self.m = r.normal(size=(2, 3, 7))
        self.p = r.random((2, 3, 144, 12))
        self.h = r.normal(size=(2, 3, 144, 4))
        self.info = r.random((2, 144, 12))

    def test_same_addresses_replay(self):
        idx, expected = rel.a.bind(self.m, self.p, self.info, self.h)
        actual = rel.fixed(self.m, self.p, self.info, self.h, idx)
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_candidate_independence(self):
        idx = rel.pick(self.h, self.p)
        self.assertTrue((np.diff(np.sort(idx, -1), axis=-1) > 0).all())
        np.testing.assert_array_equal(idx[..., :2], rel.a.select(self.h, False)[..., :2])
        np.testing.assert_array_equal(idx[:, :1], rel.pick(self.h[:, :1], self.p[:, :1]))
        main = rel.blocks(self.m, self.p, self.h, 'H')
        alone = rel.blocks(self.m[:, :1], self.p[:, :1], self.h[:, :1], 'H')
        for a, b in zip(main, alone, strict=True):
            np.testing.assert_array_equal(a[:, :1], b)

    def test_different_time_support_is_not_duplicate(self):
        h = np.zeros_like(self.h)
        p = np.ones_like(self.p)
        h[:, :, :2, 0] = 1.
        old = rel.blocks(self.m, p, h, 'H')
        h[:, :, 12, 0] = 1.
        new = rel.blocks(self.m, p, h, 'H')
        self.assertEqual(old[4].max(), 0.)
        self.assertEqual(new[4].max(), 1.)
        self.assertEqual(rel.pick(h, p)[0, 0, 2], 12)

    def test_frozen_subset(self):
        idx = np.broadcast_to(np.arange(4), (2, 3, 4))
        a = rel.blocks(self.m, self.p, self.h, 'four', idx)
        self.h[:, :, 5:] += 500.
        b = rel.blocks(self.m, self.p, self.h, 'four', idx)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_array_equal(u, v)

    def test_matched_addresses(self):
        ids = np.array([[2, 6, 7, 8], [12, 16, 20, 21]])
        for bits in range(16):
            chosen = (bits >> np.arange(4)) % 2 == 1
            z = np.zeros_like(self.h)
            pos = ids[:, None, chosen, None]
            np.put_along_axis(z, pos, np.take_along_axis(self.h, pos, 2), 2)
            for i in range(2):
                np.testing.assert_array_equal(np.flatnonzero(z[i, 0, :, 0]), ids[i, chosen])
                self.assertTrue(np.all((z[i, 0] == 0) == (z[i, 2] == 0)))
