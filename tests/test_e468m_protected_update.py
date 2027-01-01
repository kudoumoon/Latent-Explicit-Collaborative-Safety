import unittest
import numpy as np

from experiments.E4_68M_relations import protected_update as u


class ProtectedUpdateTest(unittest.TestCase):
    def test_bound_and_external_counterexample(self):
        b = np.full(8, .4)
        y = np.arange(8)==0
        x = np.empty((8,0))
        w, info = u.fit(x,b,y,'constrained')
        self.assertAlmostEqual(w[0],-.2,places=6)
        self.assertGreaterEqual(info['slack'],-1.e-7)
        self.assertEqual(info['binding'],1)
        self.assertLess(.1+w[0],0.)
        c,_ = u.fit(x,b,y,'offset')
        self.assertLess(b[0]+c[0],0.)

    def test_unconstrained_identity(self):
        x = np.arange(12)[:,None].astype(float)
        y = np.arange(12)%3==0
        b = np.zeros(12)
        np.testing.assert_allclose(u.fit(x,b,y,'offset')[0],u.fit(x,b,y,'replace')[0])

    def test_holdout(self):
        f = np.repeat(np.arange(4),4)
        x = np.arange(16.)[:,None]
        z = dict(fold=f,component=f,y=np.arange(16)%2==0)
        b = np.linspace(.1,1.,16)
        scores,_,_ = u.learn(z,b,dict(full=x,roll=x))
        z['y'][f==0] = ~z['y'][f==0]
        other,_,_ = u.learn(z,b,dict(full=x,roll=x))
        for k,s in scores.items():
            np.testing.assert_array_equal(s[f==0],other[k][f==0])
        np.testing.assert_array_equal(scores['constrained_full'],scores['constrained_exchange'])

    def test_split_error(self):
        z = dict(fold=np.arange(12)%4,component=np.zeros(12),y=np.arange(12)%3==0)
        with self.assertRaises(ValueError):
            u.learn(z,np.ones(12),dict(compact=np.ones((12,2))))
