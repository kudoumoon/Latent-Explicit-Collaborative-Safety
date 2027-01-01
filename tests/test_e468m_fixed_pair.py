import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_68M_relations import fixed_pair as fp


class TestFixedPair(unittest.TestCase):
    def test_symmetry_and_exact_odds(self):
        rng=np.random.default_rng(78)
        a,b=expit(rng.normal(size=(2,111)))
        c=rng.normal(size=111)
        p=fp.couple(a,b,c)
        self.assertTrue((p>=0.).all())
        np.testing.assert_allclose(p.sum(-1),1.)
        np.testing.assert_allclose(p[:,1]+p[:,3],a)
        np.testing.assert_allclose(p[:,2]+p[:,3],b)
        np.testing.assert_allclose(p,fp.couple(b,a,c)[:,[0,2,1,3]])
        np.testing.assert_allclose(np.log(p[:,1]*p[:,2]/(p[:,0]*p[:,3])),2*c,atol=1.e-11)
        np.testing.assert_allclose(fp.couple(a,b,np.zeros_like(c)),fp.pc.factor(p),atol=1.e-12)

    def test_boundary(self):
        a,b,c=np.meshgrid([0.,.25,.5,1.],[0.,.5,.99,1.],[-1.e3,0.,1.e3])
        p=fp.couple(a,b,c)
        self.assertTrue((p>=0.).all())
        np.testing.assert_allclose(p.sum(-1),1.)
        np.testing.assert_allclose(p[...,1]+p[...,3],a,atol=1.e-14)
        np.testing.assert_allclose(p[...,2]+p[...,3],b,atol=1.e-14)
        self.assertTrue(np.isfinite(fp.slope(p)).all())

    def test_exact_chain_rule(self):
        rng=np.random.default_rng(79)
        tr=np.ones(6,dtype=bool)
        a,b=rng.random((2,6,3))
        g,h,q=rng.normal(size=(6,3,4)),rng.normal(size=(6,2)),rng.random((6,3,3))
        x,_=fp.features('joint',a,b,g,h,q,tr)
        y=rng.random((6,3))>.5
        known=rng.random((6,3))>.1
        t=rng.normal(size=fp.pc.width(x))*.2
        def f(param):
            return fp.objective(param,x,a,b,y,known)
        for z in (t,t*0.):
            est=[(f(z+d)[0]-f(z-d)[0])/2.e-6 for d in np.eye(len(t))*1.e-6]
            np.testing.assert_allclose(est,f(z)[1],atol=1.e-8)

    def test_triangle(self):
        h=np.repeat(np.arange(3),1355)
        l=np.repeat([0,0,1355],1355)+np.tile(np.arange(1355),3)
        r=l+np.repeat([1355,2710,1355],1355)
        d=np.zeros((len(h),1))
        d[0]=.3
        d[[1,1356,2711]]=.8
        v=np.ones_like(d,dtype=bool)
        self.assertEqual(fp.consistency(d,l,r,v)[:2],[1355,2])
        v[1]=False
        self.assertEqual(fp.consistency(d,l,r,v)[:2],[1354,1])
