import unittest

import numpy as np

from experiments.E4_59_recheck.physical import tile, block, verify, supervision, K
from experiments.E4_59_recheck.prepare import aggregate, endpoints


class Physical(unittest.TestCase):
    def test_route_before_distance(self):
        bank = np.zeros((2, 34, 5, 4, 4))
        bank[:, :, -1, 0, 3] = np.arange(68).reshape(2, 34)
        np.testing.assert_array_equal(endpoints(bank)[:, 0], [3, 2, 0, 37, 36, 34])

    def test_inverse(self):
        for n in range(300):
            t, y, x = block(n)
            self.assertEqual(tile(t.stop-1, (y.stop-1)*80+x.stop-1), n)
        self.assertLess(tile(0, 4799), 0)

    def test_prefix_conservation(self):
        x = np.arange(6*6240.).reshape(6, 6240)
        expected = x[:, 1560:].sum(1).reshape(2, 3).cumsum(1)
        np.testing.assert_allclose(aggregate(x).sum(1), expected.ravel())

    def test_block_distance(self):
        poses = np.broadcast_to(np.eye(4), (13, 4, 4))
        path = np.array([[0., 0., 0.], [.35, 0., 0.]])
        d = np.random.default_rng(459).uniform(.1, 2, (13, 60, 80))
        a, _ = supervision(d, poses, path)
        b = [verify(d, poses, path, i) for i in range(300)]
        np.testing.assert_allclose(a, b, rtol=0, atol=1.e-12)
