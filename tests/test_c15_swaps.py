import unittest
import numpy as np

from experiments.E4_67C15_sources import swaps


class SwapTest(unittest.TestCase):
    def test_action_controls(self):
        p = np.zeros(144, bool)
        p[0] = True
        role = np.full(144, -1)
        role[[0, 2]] = 0
        r = np.zeros((144, 4))
        r[[0, 2], 0] = 1.
        options = list(swaps.choices(p, role, r))
        self.assertEqual(len(options), 20)
        m = np.array([(0, 0, *item, 1) for item in options])
        self.assertTrue((m[:, 8] == 0).all())
        self.assertTrue(all(len(set(row[3:7])) == 4 for row in m))
        q = r.copy()
        q[0] *= 3.
        e = swaps.effect(r[None, None], q[None], m[:, :7].astype(int).T)
        self.assertTrue(np.allclose(e*144, [3., 1.]))
        result = swaps.pool(e, m, m[:, 2] == 1, np.array([[0]]), np.array([0]))
        self.assertAlmostEqual(result['excess']['mean'], 2./144)
        self.assertEqual(result['n'], 1)
        self.assertNotIn('leave', result['excess'])

    def test_content_and_geometric_mismatch(self):
        rng = np.random.default_rng(1506)
        r = rng.normal(size=(1, 1, 144, 4))
        q = rng.normal(size=(1, 144, 4))
        idx = np.array([[0, 0, 0, 0, 1, 2, 3]]).T
        e = swaps.effect(r, q, idx)
        s = swaps.decompose(r, q, idx)
        self.assertTrue(np.allclose(s.sum(1), e[:, 0]-e[:, 1]))
        r[:, :, :2] = r[:, :, 2:4]
        self.assertEqual(swaps.decompose(r, q, idx)[0, 1], 0.)
        q[:, :2] = q[:, 2:4]
        self.assertEqual(swaps.decompose(r, q, idx)[0, 0], 0.)

    def test_missing_is_not_zero_effect(self):
        self.assertEqual(list(swaps.choices(np.ones(144, bool), np.zeros(144),
                                            np.ones((144, 4)))), [])
        self.assertEqual(swaps.pool(np.empty((0, 2)), np.empty((0, 10)),
                                    np.zeros(0, bool), None, None), dict(n=0, pairs=0))
