import unittest
import numpy as np
from experiments.E4_68M_relations import patch_scope as s


class Scope(unittest.TestCase):
    def test_missing_and_tie(self):
        err = np.array([[.01,.01],[0.,np.inf],[np.inf,np.inf]])
        ids = s.pick(err,np.array([[1,1],[0,1],[1,1]],bool))
        np.testing.assert_array_equal(ids,[0,-1,-1])

    def test_shuffling_reproduces_availability(self):
        a = np.array([[[1,1],[0,0],[1,1],[1,0],[0,1]]],bool)
        ix = s.permutation(a)
        np.testing.assert_array_equal(ix,[[2,1,0,3,4]])

    def test_both_actions_require_same_motion(self):
        label = np.array([[1,0],[1,0],[0,1]],np.int8)
        b = np.array([[[0,1,1],[0,1,0]]]*3,bool)
        mask = np.ones((3,3),bool)
        p = s.jl.panel(b[:,:,:2],label,mask[:,:2])
        self.assertTrue(p.unreachable.all())
        info, match, hit = s.relation(b,mask,p,np.arange(3))
        self.assertEqual(info['repair'],2)
        np.testing.assert_array_equal(hit,[1,1,0])
        np.testing.assert_array_equal(hit,match)
        mask[0] = False
        self.assertEqual(s.relation(b,mask,p,np.arange(3))[0]['missing_positive'],1)

    def test_equal_count_does_not_impute_missing(self):
        available = np.ones((4,len(s.PATHS)),bool)
        available[0,7] = available[1,6] = False
        sets = s.rosters(available)
        np.testing.assert_array_equal(sets['cheap_equal'].sum(-1),sets['patch_equal'].sum(-1))
        self.assertEqual(sets['cheap_equal'][0].sum(),6)
