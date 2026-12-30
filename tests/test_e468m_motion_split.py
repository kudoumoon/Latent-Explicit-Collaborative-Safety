import unittest
import numpy as np
from experiments.E4_68M_relations import motion_split as s


class MotionSplit(unittest.TestCase):
    def test_projectors(self):
        q = np.array([[[[2.,3.,4.],[5.,6.,7.]]]])
        plane = np.diag([1.,1.,0.])[None]
        normal = np.array([[[1.,0.,0.],[0.,1.,0.]]])
        n,t,h = s.split(q,plane,normal)
        np.testing.assert_array_equal(n+t+h,q)
        np.testing.assert_array_equal(t,[[[[0.,3.,0.],[5.,0.,0.]]]])
        np.testing.assert_array_equal(h,[[[[0.,0.,4.],[0.,0.,7.]]]])

    def test_unknown_keeps_baseline(self):
        base = np.ones((1,3,2,3))
        hit = np.zeros_like(base[...,0],bool)
        hit[0,1,1] = True
        after = s.restore(base,2*base,hit)
        np.testing.assert_array_equal(after[~hit],base[~hit])
        np.testing.assert_array_equal(after[hit],3*base[hit])

    def test_projection_at_zero_is_a_real_target(self):
        site = np.zeros((1,1560),bool)
        site[0,0] = True
        target = np.full(site.shape,-1)
        target[0,0] = 0
        src = dict(z=np.ones((1,49,1560)), k=np.eye(3)[None])
        p = np.zeros((1,3,1560,3))
        p[0,:,0] = (6.,6.,1.)
        c,ok,_,_,_ = s.samples(src,site,target,p)
        self.assertEqual((c['same'],c['measured_mae'],int(ok.sum())),(1,0.,1))
