import unittest

import numpy as np

from experiments.E4_67C19_validity import opportunity as o


class OpportunityTest(unittest.TestCase):
    def test_missing_is_distinct(self):
        a = np.array([[True, False], [False, False]])
        m = o.cue(a, a, .25)
        np.testing.assert_array_equal(m[:, -1], [0., 0.])
        np.testing.assert_array_equal(m[:, 2], [1., 0.])
        np.testing.assert_array_equal(m[:, 5], [0., 1.])

    def test_replicates(self):
        x = np.arange(24.).reshape(12, 2)
        y = np.tile(['PASS', 'REJECT', 'UNKNOWN'], 4)
        weights = o.value.fit(x, y)
        clone = o.train(np.tile(x, (3, 1)), np.tile(y, 3))
        for a, b in zip(weights, clone):
            for u, v in zip(a, b):
                np.testing.assert_allclose(u, v, rtol=1e-8, atol=1e-8)

    def test_replacement(self):
        a = np.array([[True, False]])
        self.assertEqual(o.cue(a, ~a, 1.)[0, -1], 1.)
