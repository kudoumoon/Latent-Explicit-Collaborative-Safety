import unittest
import numpy as np

from experiments.E4_67C12_diagnosis.exchange import split, coordinates, flip, history_ids, macro


class PairedTest(unittest.TestCase):
    def test_nonadditive(self):
        x = split(5., 9., 6., 1.)
        self.assertEqual(x['address']+x['depth'], 4.)
        self.assertTrue(flip(x['address_i'], x['address_j']))
        self.assertEqual(x['interaction'], -9.)

    def test_orientation(self):
        donors = np.array([[1, 2, 0], [2, 0, 1]])
        a = np.arange(3.)[:, None] * np.arange(34)
        z = dict(own=11*a)
        for j, peer in enumerate(donors, 1):
            z[f's{j}'] = a[peer]*10+a
            z[f'd{j}'] = a*10+a[peer]
        rows = np.array([[2, 36, 4, 38], [70, 36, 72, 38]])
        p = coordinates(z, rows, donors)
        np.testing.assert_array_equal(p['address'], [20, -20])
        np.testing.assert_array_equal(p['depth'], [2, -2])

    def test_units(self):
        ids = history_ids(np.arange(204).reshape(2, 3, 34), np.arange(2),
                          np.array([[1, 35], [35, 1], [103, 137]]))
        np.testing.assert_array_equal(ids[-1], [0, 0, 3])
        self.assertEqual(macro(np.array([1., 1., 0.]), ids), [.5, 0., 1.])
