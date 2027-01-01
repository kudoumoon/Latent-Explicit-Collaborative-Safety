import unittest

import numpy as np
from experiments.E4_68M_relations import action_envelope as env


class MotionSupport(unittest.TestCase):
    def test_angular_exclusion(self):
        a = np.zeros((1,34,3))
        radians = np.deg2rad(np.r_[0.,0.,0.,0.,23.,24.,-23.5,-24.,np.arange(8,34)*10.])
        a[0,:,0] = np.sin(radians)
        a[0,:,2] = np.cos(radians)
        a[0,1] = 0.
        a[0,3] *= .4
        d,sector,u,v = env.anchors(a)
        self.assertEqual(sector[0,1],-1)
        self.assertFalse(u[:,:,0].any() or u[:,:,2].any())
        self.assertTrue(u[0,0,3])
        np.testing.assert_array_equal(v[0,0,:8],[False,True,False,False,False,True,False,True])
        self.assertFalse(v[0].diagonal().any())
        np.testing.assert_array_equal(u[:,1],v[:,1])
        self.assertAlmostEqual(d[0,0,3],.6)

    def test_sharp_and_invariant(self):
        grid = np.array([0.,1.,2.])
        d = abs(grid[:,None]-grid[None,:])[None]
        use = d>0.
        gap = np.array([[[0.,.1],[.5,1.5],[1.9,2.]]])
        b,nearest,index = env.envelope(gap,d,use)
        np.testing.assert_allclose(b[0,1],[.9,1.1])
        np.testing.assert_allclose(nearest[0,1],[-1.,1.1])
        np.testing.assert_array_equal(index[0,1],[2,0,0])
        gap[0,1] = [1.,1.]
        np.testing.assert_array_equal(b[0,1],env.envelope(gap,d,use)[0][0,1])
        gap[0,1] = [3.,4.]
        with self.assertRaises(ValueError):
            env.envelope(gap,d,use)

    def test_boundary(self):
        np.testing.assert_array_equal(env.state(np.array([-.1,-.001,.0011,-.002]),
                                                np.array([-.002,.001,.1,0.])),[0,2,1,3])
