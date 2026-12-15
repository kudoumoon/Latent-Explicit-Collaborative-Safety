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


class OnlineTests(unittest.TestCase):
    def test_local(self):
        from stream import FOOT, local, query
        m = Memory()
        self.assertEqual(local(m,0)[0],'UNKNOWN')
        m.free = FOOT[0].copy()
        for y in [.25,.24901,.24899,.26,1.]:
            m.xy,m.ot = np.array([[1.,y]]),np.array([0])
            self.assertEqual(local(m,0)[0],query(m,0)['decision'])

    def test_translated(self):
        from stream import compact
        m = Memory()
        m.xy = np.array([[1.,.5],[1.5,0.]])
        m.cells,m.ot = np.array([3,5]),np.array([0,1])
        m2 = compact(m,np.array([1.,0.]),np.array([0.,1.]),[0],'UNION',(0,1))
        self.assertEqual(m2.cells[0],5)


class ArchiveTests(unittest.TestCase):
    def test_index(self):
        from archive import update, hint, assess
        from stream import FOOT
        index = np.empty((0,2),np.uint16)
        m = Memory()
        m.xy,m.ot = np.array([[.9,.22]]),np.array([7],np.int32)
        first = update(index,m,7)
        m.xy[:] = 3.
        self.assertTrue(hint(first,0))
        self.assertFalse(hint(first,-30))
        fresh = Memory()
        fresh.free = FOOT[0].copy()
        self.assertEqual(assess(fresh,first,0,'C12')['decision'],'UNKNOWN')
        self.assertEqual(assess(fresh,index,0,'C12')['decision'],'PASS')
        m.xy = np.array([[i*.1,.3] for i in range(35)])
        m.ot = np.full(35,8)
        nxt = update(first,m,8)
        self.assertEqual(nxt.nbytes,112)
        self.assertTrue(np.all(nxt[:,1]==8))


class RevisitTests(unittest.TestCase):
    def test_withdraw(self):
        from revisit import withdraw
        m = Memory()
        m.free = np.array([90*181+90,91*181+91,92*181+92])
        m.ft = np.arange(3)
        withdraw(m,np.array([[0.,0.]]))
        self.assertEqual(m.ft.tolist(),[2])

    def test_near_index(self):
        from revisit import nearby
        index = nearby(np.empty((0,2),np.uint16),np.array([[0.,.1]]),np.array([1]),np.zeros(2))
        newer = nearby(index,np.array([[i*.1,1.] for i in range(34)]),np.full(34,10),np.zeros(2))
        self.assertIn(1,newer[:,1])
        self.assertEqual(newer.nbytes,112)
