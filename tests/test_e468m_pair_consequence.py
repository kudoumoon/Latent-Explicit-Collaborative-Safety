import unittest
import numpy as np
from scipy.special import softmax

from experiments.E4_68M_relations import pair_consequence as c


class TestPairLaw(unittest.TestCase):
    def test_factorization_swap(self):
        a,b=np.array([1.,-2.]),np.array([3.,2.])
        p=softmax(c.law(a,b,0.),axis=-1)
        np.testing.assert_allclose(p,c.factor(p))
        p=softmax(c.law(a,b,1.),axis=-1)
        np.testing.assert_allclose(p,softmax(c.law(b,a,1.),axis=-1)[:,[0,2,1,3]])
        np.testing.assert_allclose(np.log(p[:,1]/p[:,2]),a-b)

    def test_gradients(self):
        rng=np.random.default_rng(682)
        l,r=np.array([0,0,1]),np.array([1,2,2])
        g=rng.normal(size=(3,4,3))
        q=rng.normal(size=(1,4,5)).repeat(3,0)
        tr=np.ones(3,bool)
        t=np.broadcast_to(np.arange(4),(3,4))
        known=np.ones((3,4),bool)
        known[0,1]=False
        for dim in (0,2):
            end,change,_=c.design(g,rng.normal(size=(3,dim)),q,l,r,tr)
            for second in (change,None):
                x=rng.normal(size=c.width(end)*(1 if second is None else 2))
                def f(v):
                    return c.objective(v,end,second,l,r,t,known)
                grad=f(x)[1]
                est=[(f(x+d)[0]-f(x-d)[0])/2.e-6 for d in np.eye(len(x))*1.e-6]
                np.testing.assert_allclose(grad,est,atol=1.e-8)
                altered=t.copy()
                altered[~known]=3
                self.assertEqual(f(x)[0],c.objective(x,end,second,l,r,altered,known)[0])

    def test_three_edges(self):
        h=np.arange(39).repeat(2)
        i=np.tile([6,31],39)
        l,r=c.edges(h,i)
        np.testing.assert_array_equal(h[l]//3,h[r]//3)
        np.testing.assert_array_equal(i[l],i[r])
        self.assertTrue((l<r).all())
        self.assertTrue((np.bincount(np.r_[l,r])==2).all())
        i[-1]=35
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            c.edges(h,i)

    def test_fold_prediction(self):
        rng=np.random.default_rng(77)
        g,h=rng.normal(size=(24,7,2)),rng.normal(size=(24,3))
        fold=np.repeat(np.arange(4),6)
        q=rng.normal(size=(8,7,2)).repeat(3,0)
        l=np.arange(24)
        r=l-l%3+(l+1)%3
        y=rng.integers(0,4,size=(24,7))
        state={}
        c.predict('joint',g,h,q,fold,l,r,y,np.ones_like(y,bool),h.copy(),state)
        np.testing.assert_allclose(state['joint'],state['shuffle'])
        for f in range(4):
            coef=state[f'joint_{f}']
            end,change,_=c.design(g,h,q,l,r,fold!=f)
            a,b,d=c.logits(coef,end,change,l,r)
            for k,z in [('joint',d),('off',0.)]:
                ref=softmax(c.law(a,b,z),-1)
                np.testing.assert_allclose(state[k][fold==f],ref[fold==f])
