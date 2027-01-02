import unittest
import numpy as np
from experiments.E4_69_system.ambiguity import floor, analyze


class ObservableTests(unittest.TestCase):
    def test_same_reading(self):
        self.assertEqual(floor([True,False,False], [1,1,1]), (1,True))
        self.assertEqual(floor([True,False,False], [0,1,1]), (0,False))

    def test_strict_and_absolute(self):
        a = analyze(np.array(['FREE','PENETRATION']), {'raw':np.array(['UNKNOWN']*2)},
                    {'H':np.array([.6,.7])}, np.array([[5,1,1],[5,0,1]]))['H']['raw']
        self.assertEqual(a['comparisons']['direction'], dict(n=1, win=1, tie=0, both=0))
        self.assertEqual(a['comparisons']['history']['n'], 0)
