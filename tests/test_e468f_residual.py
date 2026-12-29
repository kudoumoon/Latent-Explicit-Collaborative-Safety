import unittest
import numpy as np
from experiments.E4_68F_relations.residual import controls


class Ensemble(unittest.TestCase):
    def test_factorized_offsets(self):
        g = np.array([[.4, -.5]]*3)
        p = np.array([[[.7, .1], [.5, .25], [.15, .4]]])
        out = controls(g, p, p)
        np.testing.assert_allclose(np.diff(out['constant_motion'], axis=1),
                                   np.diff(g, axis=1))
        np.testing.assert_allclose(np.diff(out['constant_history'], axis=0), 0.)
        np.testing.assert_allclose(np.diff(np.diff(out['additive'], axis=1), axis=0), 0.,
                                   atol=1.e-14)
