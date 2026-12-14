import sys
import unittest
from pathlib import Path
import numpy as np
from wms.evidence import Memory, sense, Scan, GRID
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/E1_9_continuous'))
from probe import Room, params, poses
from statistics_p1 import interval


class EvidenceTests(unittest.TestCase):
    def test_repeated_view_and_eviction(self):
        room = Room(params(11),True)
        try:
            frame = room.sample([0.,0.,0.])
            scan = sense(frame,0)
            m = Memory()
            m.write(scan)
            prev = m.digest()
            counts = m.write(scan)
            self.assertEqual(prev,m.digest())
            self.assertEqual(counts['cells']['added'],0)
            self.assertLess(np.min(abs(m.xy[:,0]-.75)),.001)
            self.assertGreater(np.max(m.xy[:,1])-np.min(m.xy[:,1]),.8)
            m.write(Scan(np.empty(0,int),np.empty(0,int),np.empty((0,2)),np.array([-4.,0]),1))
            self.assertEqual(len(m.cells)+len(m.free),0)
        finally:
            room.close()

    def test_paired_prefix_and_reset(self):
        a,b = Room(params(12),0), Room(params(12),1)
        try:
            path = list(poses(.2,1))
            for k in ['rgb','depth','valid']:
                np.testing.assert_array_equal(a.sample(path[-1])[k],b.sample(path[-1])[k])
            def replay(future, label):
                m = Memory()
                for t,pose in enumerate(path[:12]):
                    m.write(sense(a.sample(pose),t))
                before = m.digest(),m.query(np.zeros(2),.85)
                m.write(sense(future.sample(path[12]),12))
                return before
            self.assertEqual(replay(a,0),replay(b,1))
            self.assertEqual(Memory().query(np.zeros(2),.85)['decision'],'UNKNOWN')
        finally:
            a.close()
            b.close()

    def test_touch_and_boundary(self):
        m = Memory()
        m.xy = np.array([[.75,0.]])
        m.ot = np.array([1])
        self.assertEqual(m.query(np.array([-.15,0]),.65)['observed'],'CONTACT')
        self.assertEqual(m.query(np.array([-.15,0]),.65)['decision'],'UNKNOWN')
        self.assertEqual(m.query(np.array([-.15,0]),.652)['decision'],'REJECT')
        self.assertEqual(m.query(np.array([-.15,0]),.648)['observed'],'FREE')
        self.assertAlmostEqual(interval(64,64)[0],.0125**(1/64))
        self.assertAlmostEqual(interval(0,64)[1],1-.0125**(1/64))
