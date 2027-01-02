import unittest
import numpy as np
from experiments.E4_69_system.gain import choices, difference, normalize, predict


class GainTest(unittest.TestCase):
    def test_change(self):
        a = dict(status='UNKNOWN', paid=4, q=.5)
        b = dict(status='PASS', paid=8, q=.5)
        self.assertEqual(difference(a,b), [1,0,0,0,4])
        self.assertEqual(difference(dict(b, q=.75, paid=28),b), [0,0,1,0,-20])

    def test_intercept_and_blindness(self):
        x = np.arange(8.).reshape(4,2)
        tr, te = np.arange(3), np.array([3])
        y = np.ones((4,3))
        y[3] = 10
        k = normalize(x@x.T,tr)
        np.testing.assert_allclose(predict(k,y,tr,te), np.ones((1,3)))

    def test_capacity(self):
        single, batch = choices(np.arange(6),np.ones(6),np.arange(4),
            [dict(held=[0,1]),dict(held=[2,3])],np.arange(6))
        self.assertEqual(batch.tolist(),[False,True,False,True,True,True])
        self.assertEqual(single.sum(),4)
