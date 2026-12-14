import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E1_9_corner'))
from corner import D, ANGLES, FOOT, query, event, Memory, squared
from wms.sweep import sweep_distance


class CornerTests(unittest.TestCase):
    def test_all_angles(self):
        points=np.random.default_rng(401).uniform(-1.4,1.4,(40,2))
        for a in ANGLES:
            cmd=([0,0,.85],np.deg2rad(a),1.,0.,1.)
            exact=[sweep_distance(cmd,(x,y,y)) for x,y in points]
            np.testing.assert_allclose(np.sqrt(squared(points,D[a])),exact,atol=1e-12)

    def test_margin_unknown(self):
        m=Memory()
        self.assertEqual(query(m,45)['decision'],'UNKNOWN')
        m.free=FOOT[45]
        m.xy=np.array([D[45]*1.26])
        m.ot=np.array([2])
        self.assertEqual(query(m,45)['decision'],'PASS')
        self.assertEqual(query(m,45,True)['decision'],'UNKNOWN')

    def test_event_strict(self):
        diag={'reversed_pass':1}
        r={'decision':'PASS','gap':.002}
        self.assertEqual(event('01',r,-.006,diag),1)
        self.assertEqual(event('01',r,-.005,diag),0)
        self.assertEqual(event('01',r,-.006,{'reversed_pass':0}),0)
        self.assertEqual(event('01',dict(r,gap=.001),-.006,diag),0)
