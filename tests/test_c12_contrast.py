from itertools import product
import unittest
import numpy as np

from experiments.E4_67C12_diagnosis.contrast import diff, equal_bits, exact, readout


class ContrastTest(unittest.TestCase):
    def test_signed_identity(self):
        raw = np.array(list(product([0, 1], repeat=4)), dtype=np.uint8)
        for width in (2, 4):
            rows = np.array(list(product(range(16), repeat=width)))
            np.testing.assert_array_equal(equal_bits(np.packbits(raw, axis=1), rows),
                                          (diff(raw.astype(int)[rows]) == 0).all(1))

    def test_exact(self):
        dx = np.array([[1, 1, -1], [1, 0, -1], [1, -1, -1]])
        np.testing.assert_array_equal(exact(dx, np.array([1., 1e-20, 1.])), [1, 0, -1])

    def test_cancellation(self):
        x = np.zeros((90, 34, 54))
        x[0, 0, :2] = 1
        beta = np.zeros(54)
        beta[:2] = [1, -1]
        inc = np.zeros(x.shape[:2])
        report, _ = readout(np.array([[0, 1]]), np.array([False]), x, beta, inc, inc)
        self.assertEqual(report['partition']['exact_cancel'], 1)
