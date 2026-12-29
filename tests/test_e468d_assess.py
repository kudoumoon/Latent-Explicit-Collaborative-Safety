import unittest
import numpy as np

from experiments.E4_68D_update import assess, memory


class TestEvaluation(unittest.TestCase):
    def test_within_perfect(self):
        gap = np.random.default_rng(42).normal(size=(14,3,9))
        x = .5-np.arctan(gap[:,1:]/assess.c.RADIUS)/np.pi
        stats, details = assess.within(x, gap<0, gap)
        self.assertEqual(sum(r['n'] for r in details), 14*2*9)
        for row in stats.values():
            self.assertEqual(row['relative_skill'],1)
            self.assertEqual(row['mse'],0)
        stats, _ = assess.within(np.full_like(x,.5),gap<0,gap)
        self.assertTrue(all(row['relative_skill']==0 for row in stats.values()))

    def test_extension_is_local(self):
        h = np.full((336,3,10,9),-2.)
        h[0,2,0,8] = 2
        row = dict(pred={'neutral_source':h},risk=np.full((168,2,3),.25),
                   q=np.full((168,2,3,9),.5))
        v = memory.values(row)
        self.assertTrue((v['joint']==.125).all())
        self.assertEqual((v['first']>.5).sum(),1)
        self.assertTrue(v['first'][0,0,1,8]>.5)
