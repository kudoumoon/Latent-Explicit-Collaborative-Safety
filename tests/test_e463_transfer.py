import unittest

import numpy as np

from experiments.E4_63_transfer.readout import prefix, locate, block, group_dispersion
from experiments.E4_63_transfer.record import last


class TransferTests(unittest.TestCase):
    def test_prefix(self):
        np.testing.assert_allclose(prefix(np.zeros((2, 3))), [[.5, .75, .875]]*2)

    def test_mask_and_fold_order(self):
        loc = np.zeros((2, 1, 3, 300))
        loc[0, 0, 0, 0] = 10
        loc[1, 0, 1, 0] = 10
        loc[:, 0, :, 1] = 6
        loc[:, 0, :, 2] = 80
        mask = np.zeros((3, 300), bool)
        mask[:2, :2] = True
        a, b = locate(loc, mask)
        self.assertEqual(a.tolist(), [1, 1, -1])
        self.assertEqual(b.tolist(), [1, 0, -1])

    def test_grid(self):
        x = np.repeat(np.arange(7.), 7)
        y = np.broadcast_to(x[:, None, None, None], (49, 2, 3, 2))
        d = group_dispersion(y)
        np.testing.assert_equal(d[:, 0], 2.)
        np.testing.assert_equal(d[:, 1], 0.)

    def test_clock(self):
        self.assertEqual(last([dict(v=1), dict(v=3), dict(v=0)], "v"), 1)
        self.assertEqual(last([dict(v=0)], "v"), -1)

    def test_input_paths(self):
        p = {"context.weight": np.eye(1), "context.bias": np.zeros(1),
             "local.weight": np.array([[0., 1.]]), "local.bias": np.zeros(1),
             "where.weight": np.eye(1), "where.bias": np.zeros(1),
             "risk.weight": np.array([[1., 2.]]), "risk.bias": np.array([.7])}
        h = np.ones((2, 3, 1))
        pair = np.zeros((2, 2, 3, 3, 1))
        pair[0, 0] = 1
        def predict(k):
            return block((p, (0., 1., 0., 1.), None), h, pair[1], pair, k)[0]
        np.testing.assert_allclose(predict("Context"), 1.7)
        np.testing.assert_allclose(predict("AV")[::-1], predict("other"))
        np.testing.assert_allclose(predict("plain"), 1.7+2*np.tanh(1.))
        np.testing.assert_allclose(predict("shift"), predict("plain"))
