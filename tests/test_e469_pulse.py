import unittest
import numpy as np
from experiments.E4_69_system.pulse import adaptive, permit, ARMS


class TestPulse(unittest.TestCase):
    def test_clock_and_cost(self):
        paid = [dict(q=.4, cols=list(range(8)))]
        permit(paid,.405,.5,range(56))
        for t,n in [(.40,8),(.41,57),(.5,8)]:
            with self.assertRaises(ValueError):
                permit(paid,t,.5,range(n))

    def test_unaligned(self):
        state = (.5,1.,None,None,np.arange(416),{})
        with self.assertRaisesRegex(ValueError, 'ordered ray'):
            adaptive(None,state,None,first_cols=np.arange(8)[::-1],latest=True)

    def test_ceiling(self):
        for n,again,counts,_ in ARMS.values():
            self.assertLessEqual(n+(8+sum(counts) if again else 0),64)
