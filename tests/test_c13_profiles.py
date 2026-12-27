import unittest
import numpy as np

from experiments.E4_67C13_applicability.profiles import compute, progress, T


class ProfileTest(unittest.TestCase):
    def test_time_reverse(self):
        q = progress()
        for r in q:
            self.assertEqual((r[0], r[-1]), (0., 1.))
            self.assertTrue((np.diff(r) > 0).all())
            self.assertLess(np.diff(r).max()*120, 1.5)
        np.testing.assert_allclose(np.diff(q[1]), np.diff(q[2])[::-1], rtol=0., atol=1.e-15)

    def test_actor_and_movement_clocks(self):
        a = np.tile([1., 0.], (34, 1))
        a[1] = 0.
        p = np.column_stack((.5*T, T*0.))
        g, e = compute(p, T*0., .5, None, a)
        np.testing.assert_allclose(g[:, 0], abs(progress()-.5*T)-.48)
        self.assertAlmostEqual(e[1, 0], 2./240.)
        np.testing.assert_array_equal(g[0, 1], g[1, 1])
