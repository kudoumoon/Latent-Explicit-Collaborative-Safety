import unittest

import numpy as np

from experiments.E4_67C10_evidence.locate import folds, kernel_fit, policies, squared
from experiments.E4_67C10_evidence.panel import addresses, tiles, low_support


class TestWitness(unittest.TestCase):
    def test_families(self):
        seen = []
        for tr, te in folds():
            self.assertEqual(len(te), 56)
            self.assertFalse(set(tr//56) & set(te//56))
            seen.extend(te)
        self.assertEqual(sorted(seen), list(range(336)))

    def test_ray(self):
        a = addresses([.5, .86])
        b = addresses([-.5, .86])
        self.assertEqual(set(np.r_[a, b]), set(range(182, 208)))
        t = np.zeros((480, 832))
        t[239, 416] = 1
        self.assertEqual(tiles(t)[a[0]], 1)
        q = low_support(np.full((60, 80), 3.), np.array([0., 1.]))
        self.assertEqual(q.shape, (390, 3))
        self.assertFalse(q.any())

    def test_shared(self):
        q = np.array([[[0., .9, .9], [.8, .8, .1], [0., 0., 1.]]])
        p = policies(q)
        self.assertEqual(p['shared'].tolist(), [[0, 0, 0]])
        self.assertEqual(p['longest'].tolist(), [[2, 2, 2]])
        self.assertEqual(p['individual'].tolist(), [[1, 0, 2]])

    def test_no_use_of_test_sibling(self):
        p = np.ones((4, 4))
        t, u = np.arange(2), np.arange(2, 4)
        labels = np.array([[0., 0., 1.], [0., 1., 1.]])
        def run(a):
            return kernel_fit(p, squared(np.array([[1.], [2.], [1.5], [a]])), t, u, labels)
        np.testing.assert_allclose(run(4.)[0], run(160.)[0])
        self.assertTrue(np.all(np.diff(run(4.), axis=1) >= 0))
