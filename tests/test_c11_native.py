import unittest
import numpy as np
from experiments.E4_67C11_value import risk_learn as risk


class NativeUnits(unittest.TestCase):
    def test_rare(self):
        a = np.array([[0., 1e-10, .7], [.5, 0., .7], [1., 0., .7]])
        original = a.copy()
        _, old, _ = risk._standardize(original)
        mean, inv, _ = risk._standardize(a, native_start=1)
        self.assertEqual(inv[0], old[0])
        self.assertGreater(old[1], 1e9)
        self.assertEqual(inv[1], 1.)
        self.assertEqual(inv[2], 0.)
        self.assertLess(abs(a[:, 1]).max(), 1e-10)

    def test_native(self):
        gen = np.random.default_rng(123)
        x = gen.uniform(-1., 1., (15, 3, 5))
        x[:, :, 3] *= 1e-9
        x[:, :, 4] = 1.
        y = np.tile([0, 1, 0], (15, 1))
        groups = np.arange(15).reshape(5, 3)
        fold = np.arange(5).repeat(3)
        result, audit = risk.fit(x, y, groups, np.ones(y.shape), fold, native_start=1)
        self.assertEqual(result['absolute'].beta[4], 0.)
        self.assertLess(abs(result['absolute'].beta[3]), 1e-6)
        self.assertLessEqual(audit['final']['absolute'][0]['max_slack'], 1e-12)
        for f in audit['folds']:
            self.assertLessEqual(f['scale']['validation_peak'], 2.)
