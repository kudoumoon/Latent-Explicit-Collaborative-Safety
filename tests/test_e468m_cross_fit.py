import unittest

import numpy as np

from experiments.E4_68M_relations.cross_fit import directions, make_blocks, regression


class PhysicalContrasts(unittest.TestCase):
    def test_only_changing_unblocked_sources(self):
        x = np.array([[1,0,1,1],[0,1,0,1],[0,0,0,1]],bool)
        fixed = np.zeros_like(x)
        fixed[0,2] = True
        a,b = directions(x,fixed)
        for u in (a,b):
            self.assertEqual(u.shape,(2,12))
            np.testing.assert_allclose(u.sum(1),0.,atol=1.e-12)
            np.testing.assert_allclose(u@u.T,np.eye(2),atol=1.e-12)
            self.assertTrue((u.reshape(2,3,4)[:,:,2:]==0).all())
            self.assertTrue((u@x.flatten()>0.).all())
        blocks,_ = make_blocks(np.ones(3),x,fixed,x|fixed)
        u = np.concatenate([a,b])
        np.testing.assert_allclose((np.eye(12)+u.T@u)@blocks[0][1]['cross'],np.eye(12),atol=1.e-12)

    def test_no_eligible_direction_matches_plain_solution(self):
        y = np.array([[0,1],[0,1],[0,1]],bool)
        blocks,_ = make_blocks(np.zeros(3),y,np.zeros_like(y),y)
        d = np.subtract.outer(np.arange(7.),np.arange(7.))**2
        x = np.column_stack([y.ravel(),y.ravel()])
        rows = list(regression(dict(x=d),('x',),np.arange(6),np.array([6]),x,blocks))
        gram = np.exp(-d[:6,:6]/d[:6,:6].mean())
        ref = np.linalg.solve(gram+np.eye(6),x-x.mean(0))
        for _,_,coef,_,_ in rows:
            np.testing.assert_allclose(coef,ref,atol=1.e-12)
