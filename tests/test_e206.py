import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_06_range'))
import field


class Range(unittest.TestCase):
    def test_boundary(self):
        xy = np.array([[1.25,0],[2.25,0],[-1.3,0],[0,1.26]])
        for shape,t,expected in [('S',1,[1,0,0,0]), ('W',1,[1]*4),
                                  ('L',5,[1,0,0,0]), ('L',6,[1,1,0,0])]:
            np.testing.assert_array_equal(field.mask(xy,np.zeros(2),shape,t),expected)

    def test_empty_and_delete(self):
        i = np.flatnonzero((field.GRID==[1.5,0]).all(axis=1))
        self.assertEqual(len(i),1)
        s = field.Scan(i,i,field.GRID[i],np.zeros(2),0)
        for p,n in [('SMALL',0),('WIDE_IN',0),('WIDE',1),('FORWARD',1)]:
            m,_ = field.advance(field.Memory(),s,p,[1,1])
            self.assertEqual(len(m.cells),n)
            self.assertEqual(len(m.free),n)
            self.assertEqual(field.query(m,0)['decision'],'UNKNOWN')
        self.assertEqual(len(field.Memory().cells),0)
