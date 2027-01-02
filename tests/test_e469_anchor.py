import unittest

import numpy as np

from experiments.E4_69_system.anchor import ORIGINAL, SHIFT, details, read, train_offsets


class ToyMargin:
    def decision_function(self, x):
        return x[:, 0] + x[:, -1]


class HistoryAnchor(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).random((24, 2, 9, 13, 2))
        self.x[:, 1, :, 0] = self.x[:, 0, :, 0]
        center = self.x.reshape(48, -1).mean(axis=0) / 3
        self.models = {m: (ToyMargin(), center) for m in ORIGINAL}

    def test_fixed_gaps_and_independent_requests(self):
        fit = train_offsets(self.x, self.models['uniform_pair'])
        x = self.x.reshape(-1, 9, 13, 2)
        values = read(x, self.models, fit)
        single = read(x[:1], self.models, fit)
        for name in SHIFT:
            self.assertAlmostEqual(single[name][0], values[name][0])
            np.testing.assert_allclose(np.diff(values[name].reshape(-1, 2), axis=1),
                                       np.diff(values['uniform_pair'].reshape(-1, 2), axis=1),
                                       atol=1e-12)

    def test_mixed_origins_fail(self):
        self.x[0, 1, 0, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'different start'):
            train_offsets(self.x, self.models['uniform_pair'])

    def test_threshold_and_order_are_different(self):
        y = np.array([[True, False], [False, True]])
        raw = np.array([[3., 1.], [-1., -2.]])
        result = details(raw - np.array([[2.], [-1.]]), raw, y)
        self.assertEqual(result['both_correct'], 1)
        self.assertEqual(result['free'], dict(add=1, lose=1))
        self.assertEqual(result['danger'], dict(add=0, lose=0))
        self.assertEqual(result['max_gap_change'], 0.)


if __name__ == '__main__':
    unittest.main()
