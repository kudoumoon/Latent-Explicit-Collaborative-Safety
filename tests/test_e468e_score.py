import unittest
import numpy as np
from experiments.E4_68E_foresight import score


class Cost(unittest.TestCase):
    def test_share_one_physical_charge(self):
        for joint,expected in [(True,2),(False,3)]:
            x = np.zeros((28,2,2,9))
            x[...,2] = .6
            x[:,:,0,3] = .95
            m = np.ones((28,2,2),dtype=bool)
            m[0,0] = False
            m[0,1,1] = False
            site,trigger,value,rank = score.schedule(x,m,joint)
            self.assertEqual(site[1,0],expected)
            self.assertEqual(site[0,1],3)
            self.assertEqual(rank[0,0],0)
            self.assertEqual(rank.max(),55)
            self.assertEqual(trigger[0,1],0)

    def test_each_length_needs_its_own_count(self):
        z = np.zeros((168,2,3,9))
        z[...,1] = .8
        v = dict(site=z,peak=z,conditional=z,risk=np.ones(z.shape[:-1]))
        counts = np.zeros_like(z,dtype=int)
        counts[0,0,2,1] = 4
        report,_ = score.shared({'m':v},np.full(v['risk'].shape,'PASS'),counts,
                                np.broadcast_to(np.arange(9),(168,2,9)))
        self.assertEqual(report['m_peak_solo'][1]['fixed'],0)
        self.assertEqual(report['m_peak_reuse'][1]['transfer'],1)
