import unittest
import numpy as np
from experiments.E4_68M_relations import clock_regions as cr


class ClockRegions(unittest.TestCase):
    def test_empty_region(self):
        diff = np.ones((9,24))
        mask = np.zeros((2,9),bool)
        mask[0,2] = mask[1,1] = True
        loc = np.tile([2,3,4,5],(24,1))
        parts,all_delta,rest,gate = cr.pieces(diff,np.ones(9,bool),loc,mask)
        np.testing.assert_array_equal(parts[0,0],np.full(24,.25))
        np.testing.assert_array_equal(parts[:,1],0.)
        np.testing.assert_array_equal(parts[2:],0.)
        np.testing.assert_array_equal(all_delta-rest,parts[0].sum(0))
        self.assertEqual(gate.sum(),24)

    def test_two_sided(self):
        rng = np.random.default_rng(84)
        s = rng.normal(size=(2,24))-4.
        delta = s[0]-s[1]
        p,effect = cr.perturb(s,delta)
        np.testing.assert_allclose(p,cr.probability(s)[::-1])
        self.assertAlmostEqual(effect,p[1]-p[0])
        v,r = cr.perturb(s,np.zeros((4,2,24)))
        self.assertEqual(v.shape,(4,2,2))
        np.testing.assert_array_equal(r,0.)

    def test_location_only(self):
        diff = np.zeros((8,24))
        diff[1,:] = 1.
        diff[2,:] = -1.
        mask = np.zeros((2,8),bool)
        mask[0,1] = mask[1,2] = True
        loc = np.tile([1,2,3,4],(24,1))
        parts,all_delta,rest,_ = cr.pieces(diff,np.ones(8,bool),loc,mask)
        np.testing.assert_array_equal(parts[0],parts[2])
        np.testing.assert_array_equal(all_delta,0.)
        np.testing.assert_array_equal(parts[3],0.)
        self.assertEqual(parts[2,0,0],.25)
