import unittest

import numpy as np

from experiments.E4_68M_relations import aligned_score as s


class Readout(unittest.TestCase):
    def test_arbitrary_support(self):
        source = np.array([[[.8, .1, .4], [.9, .7, .4]]])
        law = [(np.ones(2)*4, -np.ones(2)*2)]
        valid = np.array([[True, True, True], [False, False, True]])
        fixed = np.array([[0., .75], [0., 0.]])
        face = np.array([[False, False], [False, True]])
        lo, hi = s.brackets(source, valid, law, fixed, face)
        np.testing.assert_array_equal(lo, [[False, True], [False, True]])
        np.testing.assert_array_equal(hi, [[True, True], [False, True]])
        for bits in range(8):
            hit = valid & ((bits >> np.arange(3)) & 1).astype(bool)
            got = s.cs.estimate([hit[:, None]], source, law, fixed, face)[1]
            self.assertTrue((lo <= got).all() and (got <= hi).all())

    def test_relative_displacement(self):
        p = np.array([[[1., 0., 0.]]])
        plane = np.diag([1., 1., 0.])[None]
        a = np.array([[[.7, 0., 0.], [.6, 0., 0.]]])
        v = -.2*p
        past = -v[:, None]*np.array([1., .5, .25])[None, :, None, None]
        dist = s.sweep(p, plane, a, past)
        np.testing.assert_allclose(dist, [[[-.1], [0.]]], atol=1.e-10)
