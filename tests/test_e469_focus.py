import unittest

import numpy as np

from experiments.E4_69_system import focus as f


class TestFocus(unittest.TestCase):
    def test_promote_only_proofs(self):
        def result(a, b):
            return dict(carry='UNKNOWN', arms={'speed': dict(state=a, contact=False),
                                               'linear': dict(state=b, contact=False)})
        self.assertEqual(f.combine(result('PASS', 'UNKNOWN'), 'linear'), ('PASS', False))
        self.assertEqual(f.combine(result('UNKNOWN', 'UNKNOWN'), 'linear'), ('UNKNOWN', False))
        with self.assertRaises(ValueError):
            f.combine(result('REJECT', 'PASS'), 'linear')

    def test_price(self):
        for pool in (np.arange(832), np.arange(0, 832, 2)):
            cols = f.focus(pool, 17)
            self.assertEqual(len(set(cols)), 64)
            self.assertFalse(set(cols)-set(pool))
            angles = abs(f.d.THETA-f.d.THETA[17])
            self.assertLessEqual(max(angles[cols]), min(angles[np.setdiff1d(pool, cols)]))
