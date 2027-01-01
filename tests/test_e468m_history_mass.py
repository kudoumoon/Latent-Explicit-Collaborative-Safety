import unittest

import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import history_mass as hm


class SamplingMass(unittest.TestCase):
    def test_mass(self):
        mask = np.array([[True,False,False],[False]*3,[True]*3])
        np.testing.assert_allclose(hm.weights(mask),[.5,1/6,1/6,1/6])
        np.testing.assert_allclose(hm.weights(np.ones((6,33),bool)),1./198)

    def test_weighted_gradient(self):
        rng = np.random.default_rng(82)
        g,x,b = rng.normal(size=(7,5,8)),rng.normal(size=(7,6)),rng.normal(size=(7,5,2))
        t,y = rng.random((7,5))>.35,rng.random((7,5))>.7
        v = rng.normal(size=20)
        fn = lambda arg: hm.loss(arg,g,x,b,t,y)
        self.assertLess(check_grad(lambda u:fn(u)[0],lambda u:fn(u)[1],v),1.e-6)
        t[:] = True
        loss,grad = fn(v)
        a,c = hm.mf.objective(v,g[t],x,b,np.where(t),y[t])
        np.testing.assert_allclose(grad,c,atol=1.e-12)
        self.assertAlmostEqual(loss,a)
