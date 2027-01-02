import unittest
import numpy as np
from experiments.E4_69_system.uniform import alias


class Sampling(unittest.TestCase):
    def test_intermediate_transition(self):
        data = {n:np.zeros((2,49)) for n in ('times','pose','k','clock')}
        data.update(path=np.zeros((2,2,13,2)),z=np.zeros((2,49,1,1)))
        cells = np.array([[[0,0],[0,1],[1,0],[1,1]]])
        relation = np.zeros((2,2,49,13,2))
        data['z'][1,6] = 1
        relation[1,:,6] = 1
        result = alias(data,cells,relation)
        self.assertEqual(result['uniform']['same_both'],0)
        self.assertEqual(result['late']['same_both'],1)
        data['z'][1,6] = 0
        with self.assertRaises(ValueError):
            alias(data,cells,relation)
