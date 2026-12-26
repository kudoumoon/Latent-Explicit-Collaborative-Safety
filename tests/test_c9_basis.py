import unittest
import numpy as np
from experiments.E4_67C9_motion.basis import remainder, stats
from experiments.E4_67C9_motion.design import actions


class BasisTest(unittest.TestCase):
    def test_shared_terms(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(5, 34, 3))
        a[:, 0] = 0
        a[:, :, 1] = 0
        gate = actions(a)[1]
        values = (gate @ rng.normal(size=(5, 4, 1)))[:, :, 0]
        self.assertLess(stats(values, a)['max_abs'], 1e-10)
        values[:, 3] += .3
        self.assertGreater(stats(values, a)['max_abs'], .05)
        values[:, 0] = 800
        self.assertTrue(np.allclose(remainder(values, a), remainder(values[:, ::-1],
                                                                       a[:, ::-1])[:, ::-1]))
