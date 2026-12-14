import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E1_9_cross'))
from cross import layout, route, CrossRoom, sense, Memory, oracle, Scan, query, lesion
from wms.sweep import sweep_distance


class CrossTests(unittest.TestCase):
    def test_sweep_both_axes(self):
        scene=layout(401)
        room=CrossRoom(scene,'11')
        try:
            m=Memory()
            for t,step in enumerate(route(scene['a'],scene['b'])):
                m.write(sense(room.sample(step),t))
                for axis in (0,1):
                    if len(m.xy):
                        cmd=([0,0,.85],0,1.05,0.,1.)
                        d=min(sweep_distance(cmd,(v[axis],v[1-axis],v[1-axis])) for v in m.xy)-.25
                        self.assertAlmostEqual(d,query(m,axis)['gap'],places=11)
            before=m.digest()
            for k in ('AX','AY','FX','FY'):
                lesion(m,k)
            self.assertEqual(before,m.digest())
        finally:
            room.close()

    def test_single_frame_eviction(self):
        scene=layout(402)
        room=CrossRoom(scene,'01')
        try:
            scans=[sense(room.sample(x),t) for t,x in enumerate(route(scene['a'],scene['b']))]
        finally:
            room.close()
        for t,scan in enumerate(scans[:-1]):
            ref=Memory()
            ref.write(scan)
            for s in scans[t+1:-1]:
                ref.write(Scan(np.empty(0,int),np.empty(0,int),np.empty((0,2)),s.eye,s.tick))
            ref.write(scans[-1])
            self.assertEqual(ref.digest(),oracle(scan,scans).digest())
