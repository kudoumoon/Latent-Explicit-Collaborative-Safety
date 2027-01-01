import unittest

import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import sweep_clock as sc

fw = sc.fw


class CensoredSweep(unittest.TestCase):
    def test_first_source(self):
        tag = np.array(['active','static','static','none'])
        t = np.array([[.24,.26],[.51,.52],[.1,.1],[np.nan,np.nan]])
        active = np.array([1,1,0,0],bool)
        ok,obs,later = fw.windows(tag,t,active,np.array([0,1,1,0],bool))
        np.testing.assert_array_equal(np.flatnonzero(ok[0]),[5,6])
        np.testing.assert_array_equal(np.flatnonzero(ok[1]),np.arange(12,24))
        self.assertFalse(ok[2:].any())
        np.testing.assert_array_equal(obs,[1,0,0,0])
        np.testing.assert_array_equal(later,[0,1,0,0])

    def test_probability(self):
        s = np.arange(72).reshape(3,24)/8.-5.
        logq,total = fw.distribution(s)
        np.testing.assert_allclose(np.exp(logq).sum(1)+np.exp(-total),1.)
        alt = fw.distribution(s[:,::-1])[1]
        np.testing.assert_allclose(alt,total)
        ok = np.ones_like(s,bool)
        ok[1,5:] = False
        ok[2] = False
        loss,grad = fw.likelihood(s,ok)
        np.testing.assert_allclose(np.exp(-loss),[1-np.exp(-total[0]),np.exp(logq[1,:5]).sum(),np.exp(-total[2])])
        np.testing.assert_array_equal(grad[1,5:],0.)

    def test_sparse_gradient(self):
        rng = np.random.default_rng(83)
        g = rng.normal(size=(7,24,3))
        x = rng.normal(size=(13,5))
        loc = rng.integers(13,size=(7,24,4))
        times = np.column_stack([np.ones(24),fw.TIME])
        ok = np.zeros((7,24),bool)
        ok[:2,11:14] = True
        ok[2,12:] = True
        ok[3,:] = True
        fn = lambda b:fw.objective(b,g,x,loc,times,ok)
        self.assertLess(check_grad(lambda b:fn(b)[0],lambda b:fn(b)[1],rng.normal(size=13)),2.e-6)

    def test_permute(self):
        ok = np.eye(5,dtype=bool)[None]
        tr = np.array([[0,1,1,1,1]],bool)
        active = np.array([[1,1,1,1,0]],bool)
        fixed = np.array([[0,0,1,0,0]],bool)
        alt,eligible,changed = fw.permute(ok,tr,active,fixed)
        np.testing.assert_array_equal(eligible,changed)
        np.testing.assert_array_equal(alt,ok[:,[0,3,2,1,4]])

    def test_geometry_no_response_to_invalid_ray(self):
        z = np.ones((49,30,52))
        z[:,0,0] = 0.
        k = np.array([[320.,0.,312.],[0.,320.,180.],[0.,0.,1.]])
        a = np.array([[0.,0.,0.],[0.,0.,1.],[1.,0.,0.]])
        idx,g = sc.centres(z,k,a,np.array([False,True,True]))
        self.assertEqual(idx.shape,(3,24,4))
        self.assertTrue((idx>0).all() and np.isfinite(g).all())
        self.assertTrue((idx[0]==idx[0,0]).all())
