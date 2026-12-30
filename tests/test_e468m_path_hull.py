import unittest

import numpy as np

from experiments.E4_68M_relations.path_hull import score


class PathHull(unittest.TestCase):
    def test_single_motion_cannot_satisfy_inconsistent_actions(self):
        p = np.array([[[0.,1.,1.],[1.,0.,0.]]])
        values,w,kkt = score(p,np.array([[1.,1.]]))
        np.testing.assert_allclose(values['individual'],[[1,1]])
        np.testing.assert_allclose(values['shared'],[[.5,.5]])
        self.assertLess(kkt,1.e-10)
        self.assertAlmostEqual(w[0,0],.5)

    def test_duplicate_and_missing_directions(self):
        p = np.ones((3,34,5))
        y = np.zeros((3,34))
        p[0,:,4] = -1.
        p[2,:,2] = .25
        values,w,kkt = score(p,y)
        np.testing.assert_allclose(values['shared'],np.broadcast_to(
            np.array([0.,1.,.25])[:,None],y.shape),atol=1.e-12)
        self.assertTrue((w>=0).all())
        self.assertLess(kkt,1.e-10)
