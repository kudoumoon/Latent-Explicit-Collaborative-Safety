import unittest
import numpy as np
from experiments.E4_69_system.conditional import fit, train


class ConditionalTest(unittest.TestCase):
    def test_negative_direction_is_a_tie(self):
        x = np.arange(3.)[:,None]
        p, params = fit(x,np.array([1.,.5,0.]),x,monotone=True)
        np.testing.assert_allclose(p,.5)
        self.assertEqual(params['weights'][1],0.)

    def test_family_blinding(self):
        i = np.array([0,1,36,37,72,73])
        keys = np.column_stack((i,i*0,i*0))
        g = np.column_stack((i+1,i*0))
        y = np.array([[1,1],[0,0]]*3)
        def estimate():
            return train(keys,g,{'H':i/100},y)[0]
        old = estimate()
        y[:2] = 1
        for k,v in estimate().items():
            np.testing.assert_array_equal(v[:2],old[k][:2])
