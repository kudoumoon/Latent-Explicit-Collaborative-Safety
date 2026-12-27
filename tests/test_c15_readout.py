import unittest
import numpy as np

from experiments.E4_67C15_sources import readout


class ReadoutTest(unittest.TestCase):
    def test_missing_proof_is_not_hit(self):
        x = np.array([[0, 12], [1, 4]])
        use = dict(BLOCK=np.ones_like(x, bool))
        y = readout.locate(dict(H=x, near=x[::-1]), use, np.array([[0, 0], [3, 3]]),
                           np.array([0, 1]))
        self.assertEqual([y[str(i)]['H']['BLOCK']['hits'] for i in (1, 4, 12)], [1, 2, 3])
        self.assertEqual(y['4']['H']['vs']['near']['gained'], 2)
        self.assertEqual(y['4']['H']['vs']['near']['lost'], 2)
        self.assertEqual(y['12']['H']['BLOCK']['macro'], .75)
