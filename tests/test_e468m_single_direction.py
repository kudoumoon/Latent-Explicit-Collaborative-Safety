import unittest

import numpy as np
from experiments.E4_68M_relations import single_direction as d


class SingleHistoryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(379)
        self.l = np.array([0,0,1])
        self.r = np.array([1,2,2])
        self.truth = np.array([[0,1,2,3],[1,2,3,0],[3,1,0,2]])
        self.valid = self.truth != 3

    def test_matched_start_and_reversal(self):
        def measured(v, mode):
            return d.loss(v,self.l,self.r,self.truth,self.valid,mode)
        z = np.zeros((3,4))
        np.testing.assert_allclose(measured(z,'repeat')[1],measured(z,'direction')[1])
        v = self.rng.normal(size=z.shape)
        rev = np.array([0,2,1,3])[self.truth]
        for mode in ['independent','repeat','direction']:
            a,g = measured(v,mode)
            b,h = d.loss(v,self.r,self.l,rev,self.valid,mode)
            self.assertAlmostEqual(a,b)
            np.testing.assert_allclose(g,h)
            altered = np.where(self.valid,self.truth,1)
            c,j = d.loss(v,self.l,self.r,altered,self.valid,mode)
            self.assertAlmostEqual(a,c)
            np.testing.assert_allclose(g,j)
        self.assertNotAlmostEqual(measured(v,'repeat')[0],measured(v,'direction')[0])

    def test_differentiation_and_independence(self):
        for size in [0,5]:
            g,h,q = (self.rng.normal(size=shape) for shape in ((3,4,2),(3,size),(3,4,3)))
            end,_ = d.pc.standard(g,h,q,np.array([True,True,True]))
            coeff = self.rng.normal(size=d.pc.width(end))
            args = (self.l,self.r,self.truth,self.valid)
            v,grad = d.pc.objective(coeff,end,None,*args)
            a,b = d.objective(coeff,end,*args,'independent')
            self.assertAlmostEqual(a,v)
            np.testing.assert_allclose(b,grad)
            for mode in ['direction','repeat']:
                _,b = d.objective(coeff,end,*args,mode)
                for step in np.eye(len(coeff)):
                    def f(x):
                        return d.objective(coeff+x*step,end,*args,mode)[0]
                    self.assertAlmostEqual((f(1.e-5)-f(-1.e-5))/2.e-5,step@b,places=7)

    def test_grid_identity_and_swapping(self):
        for width in [0,7]:
            g,x,q = (self.rng.normal(size=shape) for shape in ((2,2,5,2),(2,5,width),(2,2,5,3)))
            q[1] = q[0]
            coef = self.rng.normal(size=3+3*width)
            stats = np.array([1.,2.,3.,4.])
            v,c = d.map_scores(coef,stats,g,x,q)
            vv,_ = d.map_scores(coef,stats,g,x[::-1],q)
            np.testing.assert_allclose(v-c+c[::-1],vv)
            top = np.array([[2,4],[0,1]])
            r = d.matched(v,c,top,np.array([[0,0,1,0]]),np.array([1]))
            np.testing.assert_allclose(r['first_exchange'][0],vv[:,:,2].T.ravel())
            np.testing.assert_allclose(r['other'][0],v[:,:,0].T.ravel())
            np.testing.assert_allclose(r['own'][0],d.selected(v,top).T.ravel())
            self.assertAlmostEqual(d.selected(v,top)[0,0],v[0,0,2])
