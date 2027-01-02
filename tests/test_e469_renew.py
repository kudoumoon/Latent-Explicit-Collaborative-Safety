import unittest
import numpy as np

from experiments.E4_69_system.interaction import transform
from wms.renew import motion_gap, certify, tc, can_wait


class Renewal(unittest.TestCase):
    def test_common_drift(self):
        a = np.random.default_rng(12).normal(size=(9,13,2))
        b = a+a.mean(0)+a.mean(1,keepdims=True)
        np.testing.assert_allclose(transform(a,'interaction'),transform(b,'interaction'),atol=1e-12)
        self.assertGreater(np.linalg.norm(transform(a,'raw')-transform(b,'raw')),0.)

    def test_contact_delay(self):
        a = tc.Disk(np.array([0.,.82]),.02,1e-7)
        x = np.array([[0.,.8]])
        for u,t,known in [(.675,.725,True),(.575,.625,False)]:
            lo,hi = motion_gap(a,a,x,x,u,t,.75,np.array([0.,.6]))
            self.assertEqual(lo>=-.001 and hi<=.001,known)
            self.assertTrue(lo<0<hi)

    def test_brake(self):
        self.assertFalse(can_wait(tc.Disk(np.array([0.,.65]),.02,1e-6),
                                  .5,np.array([0.,1.]),.6,.625,.75))

    def test_unseen_not_free(self):
        grid = np.zeros((1,2))
        a = np.empty((0,2))
        r = certify([(0.,a),(.5,a)],np.array([0.,1.]),.6,.625,.70,grid,grid,.004)
        self.assertEqual(r['state'],'UNKNOWN')
        self.assertFalse(r['more'])
        with self.assertRaises(ValueError):
            certify([(0.,a),(.75,a)],np.array([0.,1.]),.6,.625,.70,grid,grid,.004)
