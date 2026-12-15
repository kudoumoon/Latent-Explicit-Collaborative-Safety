import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_keep'))
from keep import Memory, shrink, payload


class KeepTests(unittest.TestCase):
    def test_no_alias_and_order(self):
        m = Memory()
        m.xy = np.array([[.8,0.],[.1,.2],[-.8,0.]])
        m.cells = np.array([1,2,3])
        m.ot = np.array([1,3,2], np.int32)
        m.free = m.cells.copy()
        m.ft = m.ot.copy()
        def cut(rule, angles=(0,5)):
            return shrink(m,(1,1),rule,angles,np.array([1.,0.]))
        self.assertEqual(cut('UNION').digest(),cut('UNION',(5,0,0)).digest())
        self.assertEqual(cut('UNION').cells[0],1)
        self.assertEqual(cut('REVERSE').cells[0],3)
        self.assertEqual(cut('LATEST').cells[0],2)
        self.assertEqual(cut('NEAR').cells[0],2)
        self.assertEqual(payload(cut('UNION')),40)
        cut('UNION').xy[0] = 0.
        self.assertEqual(m.xy[0,0],.8)
