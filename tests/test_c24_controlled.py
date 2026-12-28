import unittest
import numpy as np
from experiments.E4_67C24_reader.controlled import retain, replay


class Controlled(unittest.TestCase):
    def setUp(self):
        self.risk = np.full((2, 2, 3), .1)
        self.base = np.full(self.risk.shape, 'PASS', dtype='<U7')
        self.p = np.full((2, 2, 3, 9), .05)
        self.p[:, 0, :, 3] = .9
        self.p[:, 1, :, 8] = .6
        self.c = np.zeros((2, 2, 3, 9, 9))
        self.c[:, 0, :, 3, 5] = 1.
        self.keep = np.ones_like(self.p[:, :, 0], dtype=bool)

    def test_feedback_on_one_side_only(self):
        def query(i, side, pos):
            return np.broadcast_to((i == 1)[:, None], (len(i), 3))
        t = replay(self.base, self.risk, self.p, self.c, self.keep, 'H', query)
        np.testing.assert_array_equal(t['plan'], [[3, 3], [5, 17]])
        self.assertTrue((t['verdict'][:, 0] == 'PASS').all())
        self.assertTrue((t['verdict'][0, 1, 1] == 'PASS').all())
        self.assertTrue((t['verdict'][1, 1] == 'REJECT').all())
        self.assertTrue((self.base == 'PASS').all())

    def test_shared_capacity(self):
        keep = retain(self.p, self.base == 'PASS')
        self.assertTrue((keep.sum((1, 2)) == 4).all())
        self.assertTrue(keep[:, 1, 8].all() and keep[:, 0, 3].all())

    def test_unknown_cannot_count_as_miss(self):
        with self.assertRaises(ValueError):
            replay(self.base, self.risk, self.p, self.c, self.keep, 'H',
                   lambda *args: np.full((2, 3), -1))
