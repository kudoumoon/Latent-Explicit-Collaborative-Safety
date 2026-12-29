import unittest

import numpy as np

from experiments.E4_67C17_intent import feedback, stale


class StaleTests(unittest.TestCase):
    def test_irreducible(self):
        y = np.array([1, 0, 1, 1, 1], bool)[None, :, None]
        s = stale.decomposition(np.array([[.5]]), y)
        self.assertAlmostEqual(s['brier'], .25)
        self.assertAlmostEqual(s['floor'], .16)
        self.assertAlmostEqual(s['excess'], .09)

    def test_old_does_not_clear_current(self):
        base = np.array(['PASS', 'UNKNOWN', 'REJECT'])
        hit = np.array([True, True, False])
        self.assertEqual(feedback.certify(base, hit, hit, ~hit).tolist(), base.tolist())

    def test_no_time_substitute(self):
        a = np.ones((2, 9, 3))
        r, t = stale.local(a, -a, a[..., 0], 'H')
        other, _ = stale.local(a, -a, a[..., 0]*3, 'geometry')
        np.testing.assert_array_equal(other, r[..., :4])
        self.assertEqual(t.shape, (2, 9, 3, 6))
        with self.assertRaises(ValueError):
            stale.local(a, -a, a[..., :1], 'H')
