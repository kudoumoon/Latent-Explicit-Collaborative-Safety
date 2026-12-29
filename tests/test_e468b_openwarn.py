import unittest

import numpy as np

from experiments.E4_68B_value.openwarn import targets


class AlertLabels(unittest.TestCase):
    def test_keep_missing_positive_and_excluded(self):
        x = np.array([[1, 1, 0, -1]])
        y = targets(x, np.array([[True, False, False, True]]), (x >= 0)[..., None])
        np.testing.assert_array_equal(y['risk'], x)
        np.testing.assert_array_equal(y['support'], [[1, 0, 0, -1]])
