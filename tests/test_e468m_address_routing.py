import unittest

import numpy as np

from experiments.E4_68M_relations import event_routing as r


class AddressRouting(unittest.TestCase):
    def test_measure(self):
        q = np.array([[[0.,.3,.2],[0.,0.,0.]]])
        b = np.array([[0.,1.,-1.]])
        np.testing.assert_allclose(r.tilt(q,b*0+7),q)
        w = r.tilt(q,b)
        self.assertEqual(w[0,0,0],0.)
        np.testing.assert_allclose(w.sum(-1),q.sum(-1))
        self.assertAlmostEqual(w[0,0,1]/w[0,0,2],1.5*np.exp(2.))

    def test_full_exchange_and_mask(self):
        rng = np.random.default_rng(772)
        q = rng.random((3,3,6))
        design = rng.normal(size=(3,6,4))
        geo = rng.normal(size=4)
        key = rng.normal(size=(2,3,6,4))
        value = rng.normal(size=(2,3,6,3))
        masks = np.zeros((3,3,6),bool)
        masks[:,1] = True
        masks[:,2,:3] = True
        base = rng.normal(size=(2,3))
        for name in r.ARMS:
            out = r.exchanges(name,q,design,geo,key,value,base,masks)
            for ix in range(3):
                for j in range(2):
                    for t in range(3):
                        k, v = key[j].copy(), value[j].copy()
                        if t in (0,2):
                            k[masks[:,ix]]=key[1-j][masks[:,ix]]
                        if t in (1,2):
                            v[masks[:,ix]]=value[1-j][masks[:,ix]]
                        b = r.bias(name,k,design,geo)
                        if name in ('plain','geometry'):
                            np.testing.assert_allclose(out[:,ix,1,j],out[:,ix,2,j])
                        raw = q*np.exp(b[:,None])
                        w = raw*(q.sum(-1)/raw.sum(-1))[...,None]
                        expected = base[j]+np.einsum('hti,hit->h',w,v-v.mean(1,keepdims=True))
                        np.testing.assert_allclose(out[:,ix,t,j],expected,atol=1.e-11)

    def test_signed_readout(self):
        rng = np.random.default_rng(163)
        x = rng.normal(size=(2,9,11))
        beta = rng.normal(size=(11,3))
        q = rng.random((2,5,3,9))
        b = rng.normal(size=(2,5,9))
        w = r.tilt(q,b)
        pooled = (w-w.mean(-1,keepdims=True))@x[:,None]
        np.testing.assert_allclose(np.einsum('hatd,dt->ha',pooled,beta),
                                   r.local(q,b,(x@beta)[:,None]))
        key = rng.normal(size=(2,1,9,4))
        design = rng.normal(size=(2,5,9,4))
        g = rng.normal(size=4)
        np.testing.assert_allclose(r.bias('ratio',key,design,g),
                                   r.bias('direct',key,design,g)-r.bias('geometry',key,design,g))
        np.testing.assert_allclose(r.bias('broadcast',key,design,g),
                                   r.bias('ratio',key.mean(-2,keepdims=True),design,g))
