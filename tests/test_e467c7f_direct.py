import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C7F_relations import direct


class DirectResponse(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(46773)
        self.x = np.column_stack((rng.normal(size=(13, 2)), np.ones(13)))
        self.q = np.zeros((13, 6, 80))
        self.q[:, :, :8] = rng.integers(0, 5, (13, 6, 8))/4
        self.q[::2, 2:] = 0.
        self.y = rng.integers(0, 2, (13, 6))
        self.w = rng.dirichlet(np.ones(13))

    def test_matches_exact_weighted_ridge(self):
        coef, info = direct.direct(self.x, self.q, self.y, self.w)
        json.dumps(info, allow_nan=False)
        self.assertTrue(info['converged'])
        self.assertLessEqual(info['relative_residual'], 1e-8)
        # Explicit row design for this small reference only.
        valid = self.q.any(axis=2)
        i, a = np.nonzero(valid)
        self.assertEqual(info['valid_actions'], len(i))
        design = (self.x[i, :, None]*self.q[i, a, None, :]).reshape(len(i), -1)
        weight = self.w[i]/valid.sum(axis=1)[i]
        rhs = design.T @ (weight*self.y[i, a])
        gram = (design.T*weight) @ design + .01*np.eye(coef.size)
        expected = np.linalg.solve(gram, rhs)
        np.testing.assert_allclose(coef.ravel(), expected, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(info['objective'],
                               weight @ (design @ expected-self.y[i, a])**2
                               + .01*(expected @ expected), places=10)
        # Invalid rows never count, even when their label changes.
        self.y[~valid] = 1-self.y[~valid]
        other, _ = direct.direct(self.x, self.q, self.y, self.w)
        np.testing.assert_array_equal(other, coef)

    def test_zero_target_and_empty_source(self):
        self.y.fill(0)
        coef, info = direct.direct(self.x, self.q, self.y, self.w)
        self.assertTrue(info['converged'])
        self.assertEqual(info['iterations'], 0)
        self.assertFalse(coef.any())
        self.q[0] = 0
        with self.assertRaises(ValueError):
            direct.direct(self.x, self.q, self.y, self.w)

    def test_iteration_cap_is_reported(self):
        with patch.object(direct, 'LIMIT', 1):
            _, info = direct.direct(self.x, self.q, self.y, self.w)
        self.assertEqual(info['iterations'], 1)
        self.assertFalse(info['converged'])
