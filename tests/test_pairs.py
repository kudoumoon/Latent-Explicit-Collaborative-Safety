import sys
import unittest
from pathlib import Path

import numpy as np
from wms.evidence import Scan
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E1_9_pairs'))
from panel import Packed, event, predict, rates


def scan(t, point=None, eye=0.):
    return Scan(np.array([],int),np.array([16380] if point is not None else [],int),
                np.array([] if point is None else [[point,0.]]).reshape(-1,2),
                np.array([eye,0.]),t)


class PairTests(unittest.TestCase):
    def test_order_cost_drop(self):
        for name, stamps in [('OLD',[2,0]),('PREV',[2,1]),('LATEST',[2,-1])]:
            m=Packed()
            for t,x in enumerate([0.,.01,.02]):
                self.assertEqual(m.write(scan(t,x),name)['bytes'],28)
            self.assertEqual(m.ot.tolist(),[stamps])
            predict(m,name)
            m.write(scan(3,eye=3.01),name)
            self.assertEqual(m.ot.tolist(),[[2,-1]])
            m.write(scan(4,eye=4.),name)
            m.write(scan(5),name)
            self.assertEqual(m.digest(),Packed().digest())

    def test_promote_and_overflow(self):
        m=Packed()
        m.write(scan(0,.02),'OLD')
        m.write(scan(1,0.),'OLD')
        m.write(scan(2,eye=3.01),'OLD')
        self.assertEqual(m.ot.tolist(),[[0,-1]])
        with self.assertRaises(ValueError):
            m.write(scan(32768),'OLD')

    def test_endpoint(self):
        for old, leak, stop in [(1,0,0),(0,0,0),(1,1,0),(2,0,1)]:
            self.assertEqual(event(dict(deep_old=old,new_leak=leak,new_stop=stop)),
                             int(old==1 and not leak and not stop))
        m=Packed()
        out=predict(m,'CURRENT')
        self.assertTrue(all(x['decision']=='UNKNOWN' for x in out.values()))
        self.assertIsNone(rates([dict(reference='FREE',stable=1,**out[41])])['FSR'][2])
