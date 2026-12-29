import unittest

import numpy as np
from experiments.E4_67C14_relations.transport import fit


class TestTransport(unittest.TestCase):
    def test_no_held_label_and_equivalent_duplication(self):
        x = np.array([[[0.], [0.]], [[1.], [1.]], [[.5], [.2]]])
        y = x[:2]*2.
        eligible = np.array([[True, True], [True, False]])
        y[1, 1] = np.nan
        result, param = fit(dict(geo=x), y, eligible, [2])
        self.assertAlmostEqual(result[0, 0, 0], 1.)
        self.assertAlmostEqual(param['geo'][0], .5)
        self.assertLess(abs(result[0, 1, 0]-.4), .001)
        eligible[0, 0] = False
        other, _ = fit(dict(geo=x), y, eligible, [2])
        np.testing.assert_allclose(result, other, atol=1.e-14)
