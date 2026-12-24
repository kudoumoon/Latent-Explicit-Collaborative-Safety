import unittest

import numpy as np

from experiments.E4_67CR_inventory.score import contrast, gram, ridge, samples, weights
from experiments.E4_67CR_inventory.targets import inverse_depth


class InventoryTests(unittest.TestCase):
    def test_groups(self):
        np.testing.assert_allclose(weights([1, 1, 2]), [.25, .25, .5])

    def test_kernel_matches_explicit_fit(self):
        rng = np.random.default_rng(453)
        x, y = rng.normal(size=(10, 5)), rng.normal(size=(10, 3))
        tr = np.arange(10) < 8
        w = weights([0, 0, 1, 1, 1, 2, 3, 4])
        z = x - w @ x[tr]
        z /= np.sqrt(w @ (z[tr]**2).sum(1))
        c = z[tr].T*w
        m = w @ y[tr]
        expected = m + z @ np.linalg.solve(c @ z[tr] + .01*np.eye(5), c @ (y[tr]-m))
        np.testing.assert_allclose(ridge(gram(x, tr, w), y, tr, w), expected, atol=1e-11)

    def test_dev_isolation(self):
        x = np.arange(40, dtype=float).reshape(10, 4)
        y = np.arange(10, dtype=float).reshape(10, 1)
        tr = np.arange(10) < 8
        w = weights(np.arange(8))
        expected = ridge(gram(x, tr, w), y, tr, w)
        y[~tr] = -10e5
        x[-1] = -10e6
        np.testing.assert_allclose(ridge(gram(x, tr, w), y, tr, w)[:-1], expected[:-1])

    def test_no_imputation(self):
        x = dict(depth_m=np.array([[[2., 0], [4., .5]]]), rgb=np.zeros((1, 2, 2, 3)))
        self.assertEqual(inverse_depth(x, 0), [.5, None, .25, 2.])
        x['depth_uv'] = np.array([[[1, 0], [0, 0]], [[1, 1], [0, 1]]])
        self.assertEqual(inverse_depth(x, 0), [None, .5, 2., .25])

    def test_duplicate_inputs(self):
        rows = [dict(key='x', index=i, label=l, command=[1, 0, 0], now=[1, 2, 3, 4], early=None)
                for i, l in enumerate(['CONTACT', 'FREE', 'BLOCK'])]
        ids, y = samples(rows, 'risk')
        self.assertEqual(ids.tolist(), [0, 2])
        self.assertEqual(y[:, 0].tolist(), [0, 1])
        self.assertEqual(samples(rows, 'now')[0].tolist(), [0])
        self.assertEqual(samples(rows, 'early')[0].size, 0)

    def test_no_false_interval(self):
        d = contrast({'a': np.array([2., 1., 1.]), 'b': np.zeros(3)}, np.array([1, 1, 2]), 'a', 'b')
        self.assertEqual(d['mean'], 1.25)
        self.assertNotIn('interval', d)
        self.assertEqual(d['leave_one_out'], [1., 1.5])

    def test_train_constant_kernel(self):
        with self.assertRaises(ValueError):
            gram(np.zeros((3, 4)), np.array([True, True, False]), np.ones(2)/2)
