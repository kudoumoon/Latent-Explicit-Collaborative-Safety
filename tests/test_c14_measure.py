import unittest

import numpy as np
from experiments.E4_67C14_relations.measure import errors, metric


class TestMeasurement(unittest.TestCase):
    def test_future_is_relative_to_query(self):
        path = np.zeros((2, 3, 5, 2))
        bias = np.array([3., 4.])
        err = errors(path, path+bias)
        self.assertTrue((err['query'] == 5.).all())
        self.assertTrue((err['late'] == 0.).all())

    def test_different_mass(self):
        x = np.array([[1., 1.], [0., 0.]])
        m = metric(x, np.array([[True, True], [True, False]]),
                   np.array([0, 3]), np.array([0, 1]))
        self.assertEqual(m['macro'], .5)
        self.assertEqual(m['mean'], 2./3.)
        self.assertEqual(m['leave'], [0., 1.])
