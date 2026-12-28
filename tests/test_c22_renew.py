import unittest
import numpy as np

from experiments.E4_67C22_segment import renew
from wms.segment_certificate import brake_bound


class Renewal(unittest.TestCase):
    def test_nonmonotone_grants(self):
        g = np.array([[False, False, True, False, True], [False]*4+[True]])
        np.testing.assert_equal(renew.deadlines(g, True), [.5, -1.])
        np.testing.assert_equal(renew.deadlines(g, False), [.75, .75])

    def test_request_gate(self):
        go = renew.allow_again
        self.assertTrue(go(True, False, True, True))
        self.assertFalse(go(True, False, True, False))
        self.assertFalse(go(False, True, True, True))
        self.assertTrue(go(True, True, False, False))
        self.assertFalse(go(True, False, False, True))

    def test_suffix_clock(self):
        x, y = np.array([.1, .7]), np.zeros(2)
        partial = brake_bound(x, y, .8, .75, .1, start=.625)
        self.assertGreater(partial[0], .3)
        self.assertLessEqual(partial[1], -.1+1.e-10)
        with self.assertRaises(ValueError):
            brake_bound(x, y, .8, .75, .1, start=.76)
