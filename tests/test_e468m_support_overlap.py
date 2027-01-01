import unittest
import numpy as np
from experiments.E4_68M_relations import support_overlap as so


class OverlapTests(unittest.TestCase):
    def test_expectation(self):
        first = (np.arange(64)%2 == 0)[None]
        rows = np.repeat(first,2,0)
        z = so.overlap(5,np.ones(64),np.ones(64,bool),rows,rows)
        self.assertEqual(z['expected'][0],16.)
        self.assertEqual(z['cap'][0],32)
        self.assertEqual(z['floor'][0],0)
        self.assertEqual(z['draw'][0,0],32)
        np.testing.assert_array_equal(*z['draw'])
        self.assertTrue((z['draw'][:,1:]<32).any())

    def test_deterministic_overlap(self):
        a = np.eye(4,dtype=bool)
        z = so.overlap(72,np.ones(4),np.ones(4,bool),a,a)
        self.assertTrue((z['draw']==1).all())
        np.testing.assert_array_equal(z['expected'],z['floor'])
        np.testing.assert_array_equal(z['expected'],z['cap'])

    def test_invalid_support(self):
        a = np.eye(4,dtype=bool)
        with self.assertRaises(ValueError):
            so.overlap(0,np.ones(4),np.arange(4)>0,a,a)

    def test_fold_isolation_and_zero_intervention(self):
        r = np.random.default_rng(9)
        x = r.normal(size=(12,6,2))
        design = {'joint':x,'joint_base':x[:,:,:1]}
        for i in range(so.R):
            design['rand'+str(i)] = x
        y = np.tile(np.arange(6)%2==1,(12,1))
        z = dict(y=y,active_block=y,gate=np.ones_like(y),
                 component=np.arange(12),fold=np.arange(12)%4)
        scores,_,_ = so.fit(z,design)
        z['y'] = y.copy()
        z['y'][::4] = ~y[::4]
        other,_,_ = so.fit(z,design)
        np.testing.assert_array_equal(scores['joint'][::4],other['joint'][::4])
        np.testing.assert_array_equal(scores['joint'],scores['frozen0'])
        self.assertGreater(abs(scores['zero']-scores['joint']).max(),0.)
