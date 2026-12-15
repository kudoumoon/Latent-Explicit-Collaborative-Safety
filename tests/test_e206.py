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

    def test_direction_and_recovery(self):
        pts = np.array([[2.1,0],[1,1.7],[1,-1.7]])
        for hint,ok in [(60,[0,1,0]),(-60,[0,0,1])]:
            np.testing.assert_array_equal(field.mask(pts,np.zeros(2),'H',5,hint),ok)
            np.testing.assert_array_equal(field.mask(pts,np.zeros(2),'H',6,hint),[1,0,0])

    def test_interval(self):
        for k,label in [(0,'REFUTED'),(6,'INCONCLUSIVE'),(60,'SUPPORTED')]:
            c = [dict(event=int(i<k),reverse=0) for i in range(60)]
            self.assertEqual(field.hypothesis(c,True)['RANGE']['outcome'],label)

    def test_select(self):
        from representative import choose
        i = np.flatnonzero((field.GRID==[1.5,0]).all(axis=1))
        m = field.Memory()
        s = field.Scan(i,i,field.GRID[i]+.01,np.zeros(2),0)
        m.write(s)
        q = field.Scan(i,i,field.GRID[i],np.zeros(2),1)
        self.assertEqual(len(choose(m,q,'first').cells),0)
        self.assertEqual(len(choose(m,q,'central').cells),1)
        self.assertEqual(len(choose(m,s,'central').cells),0)
        self.assertEqual(len(choose(m,s,'last').cells),1)

    def test_spare(self):
        from spare import extras
        a,b = field.Memory(), field.Memory()
        a.cells, b.cells = np.array([0,0]), np.array([0])
        a.xy, b.xy = np.array([[.01,0],[.02,0]]), np.array([[0.,0]])
        a.ot, b.ot = np.array([1,2]), np.array([3])
        for rule,limit,expected in [('oldest',2,[0]),('spread',2,[1]),('spread',1,[])]:
            np.testing.assert_array_equal(extras(a,b,np.zeros(2),rule,limit),expected)
        self.assertFalse(len(extras(a,b,np.array([3.,0]),'oldest',2)))

    def test_spare_replay(self):
        from spare import replay
        i = np.flatnonzero((field.GRID==[1.5,0]).all(axis=1))
        scans = [field.Scan(i,i,field.GRID[i]+t*.01,np.zeros(2),t) for t in range(2)]
        for rule,n in [('last',0),('oldest',1),('spread',1)]:
            _,history = replay(scans,rule)
            self.assertEqual(history[-1]['spare'],n)
            self.assertEqual(history[-1]['payload'],40+28*n)
