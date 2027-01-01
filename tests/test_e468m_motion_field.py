import unittest
import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import azimuth as az

mf = az.mf


class MotionField(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(82)

    def test_gradient(self):
        x = self.rng.normal(size=(6,4))
        g = self.rng.normal(size=(6,8,3))
        b = self.rng.normal(size=(6,8,7))
        t = np.where(self.rng.random(size=(6,8))>.3)
        v = self.rng.normal(size=31)
        y = self.rng.random(len(t[0]))
        fn = lambda u: mf.objective(u,g[t],x,b,t,y)
        self.assertLess(check_grad(lambda z:fn(z)[0],lambda z:fn(z)[1],v),2.e-6)

    def test_plane_and_sector(self):
        theta = np.arange(34)*np.pi/16
        row = np.stack([np.sin(theta),.1*np.cos(theta),np.cos(theta)],-1)
        row[1] = 0.
        row[2] = row[0]
        a = row[None]
        masks = [mf.exposure(a,k) for k in range(3)]
        for train,test in masks[:2]:
            self.assertFalse((train & test).any())
            self.assertFalse(train[0,[0,2]].any())
            self.assertTrue(train[0,1])
            psi = mf.plane_basis(a,train)
            np.testing.assert_allclose(psi,mf.plane_basis(a,masks[2][0]),atol=1.e-12)
            np.testing.assert_array_equal(psi[0,1],[1.,0.,0.,0.,0.,0.,0.])
        np.testing.assert_array_equal(masks[0][1]|masks[1][1],np.arange(34)[None]!=1)

    def test_exclusion(self):
        x = self.rng.normal(size=(12,40))
        tr = np.arange(12)<8
        v,t = mf.span(x,tr)
        x[~tr] += 2.
        r,q = mf.span(x,tr)
        np.testing.assert_allclose(t,q)
        np.testing.assert_allclose(v[tr],r[tr])
        g = self.rng.normal(size=(12,7,6))
        psi = self.rng.normal(size=(12,7,7))
        keep = tr[:,None] & (np.arange(7)!=4)
        y = self.rng.random((12,7))>.75
        for data in (v,v[:,:0]):
            s,d,b,_ = mf.learn(g,data,psi,keep,y)
            _,_,other,_ = mf.learn(g,data,psi,keep,y ^ ~keep)
            np.testing.assert_array_equal(b,other)
            if data.shape[1]==0:
                np.testing.assert_array_equal(d,np.zeros_like(s))

    def test_spatial_shift(self):
        x = self.rng.normal(size=(12,6))
        v = np.arange(12)%3!=0
        a,b = mf.moments(x,v,(3,4))
        np.testing.assert_allclose(a[0],b[0])
        self.assertGreater(abs(a[1:]-b[1:]).max(),.01)
        x[~v] += 10.
        np.testing.assert_array_equal(a,mf.moments(x,v,(3,4))[0])
