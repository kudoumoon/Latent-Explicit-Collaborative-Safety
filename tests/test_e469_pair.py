import unittest
import numpy as np
from experiments.E4_69_system.time_pair import Profile, train, influence, FRAMES


class TimePair(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(20,2,10))
        y = np.tile([1,0],(20,1))
        q = rng.normal(size=(5,10))
        for paired in (True,False):
            _,a = train(x,y,q,paired)
            _,b = train(x[:,::-1],y[:,::-1],q,paired)
            np.testing.assert_allclose(a,b,atol=1e-10)

    def test_local_time(self):
        z = np.ones((49,30,52))
        args = (np.array([[320.,0.,311.5],[0.,320.,179.5],[0.,0.,1.]]),
                np.tile(np.eye(4),(49,1,1)), np.array([0.,-1.,0.]),np.arange(49)/24)
        p = np.linspace([0.,0.,0.],[0.,0.,1.],13)
        original = influence(Profile(z,*args,frames=np.arange(49)),p)
        z[5] *= 2
        updated = influence(Profile(z,*args,frames=np.arange(49)),p)
        np.testing.assert_array_equal(original[FRAMES], updated[FRAMES])
        np.testing.assert_array_equal(np.flatnonzero((updated!=original).any((1,2))),[5])
        with self.assertRaises(ValueError):
            influence(Profile(z,*args),p)
