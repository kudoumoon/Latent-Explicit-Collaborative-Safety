import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/E2_05_write'))
from door import Memory, Scan, query, select
from score import compare, interval, measures


class DoorTests(unittest.TestCase):
    def test_orientation(self):
        xy = np.array([[.8,y] for y in [-.65,-.3,-.2,.2,.3,.65]])
        frame = {'K':np.array([[52,0,47.5],[0,52,35.5],[0,0,1]]),
                 'camera_to_world':np.array([[0,0,-1,0],[-1,0,0,0],[0,1,0,.85],[0,0,0,1]])}
        scan = Scan(np.array([8]),np.arange(6),xy,np.zeros(2),0)
        def keep(p, y):
            return set(select(scan,frame,p,(0,y)).cells)
        self.assertEqual(keep('EXIT',15),keep('FLIP',-15))
        self.assertNotEqual(keep('EXIT',15),keep('EXIT',-15))
        self.assertTrue({0,5} <= keep('EDGE',15))
        self.assertTrue(0 in keep('EXIT',15) and 5 not in keep('EXIT',15))
        self.assertEqual(keep('PATH',15),keep('NEAR',15))
        self.assertEqual(keep('PATH',0),keep('EXIT',0))
        self.assertEqual(len(keep('ALL',15)),6)

    def test_unknown_and_contact(self):
        m = Memory()
        self.assertEqual(query(m,0)['decision'],'UNKNOWN')
        m.xy, m.ot = np.array([[.5,.25]]),np.array([1])
        self.assertEqual(query(m,0)['decision'],'UNKNOWN')
        m.xy[0,1] -= .002
        self.assertEqual(query(m,0)['decision'],'REJECT')
        self.assertEqual(query(Memory(),0)['decision'],'UNKNOWN')

    def test_success(self):
        def row(p, d):
            return dict(episode='e',angle=0,policy=p,decision=d,truth='PENETRATION',reference=-.006,ns=1)
        rows = [row('a','REJECT'),row('b','UNKNOWN')]
        self.assertEqual(compare(rows,'a','b')['event'],1)
        self.assertEqual(compare(rows,'a','b')['saved'],0)
        self.assertIsNone(measures(rows)['fsr'])
        self.assertIsNone(measures(rows)['fpr'])
        rows.extend([dict(row('a','UNKNOWN'),angle=1,truth='CONTACT',reference=0.),
                     dict(row('b','PASS'),angle=1,truth='CONTACT',reference=0.)])
        self.assertEqual(compare(rows,'a','b')['event'],0)

    def test_interval(self):
        self.assertAlmostEqual(interval(0,60)[1],1-.025**(1/60))
        self.assertTrue(interval(1,60)[1]<.1<interval(2,60)[1])
        self.assertTrue(interval(11,60)[0]<.1<interval(12,60)[0])
