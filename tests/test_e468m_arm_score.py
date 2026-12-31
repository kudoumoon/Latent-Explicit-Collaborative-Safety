import unittest

import numpy as np

from experiments.E4_68M_relations import arm_score as a


class ArmScore(unittest.TestCase):
    def test_mixed_intervention(self):
        # Two independent actions with the same recorded label but different origins.
        pos = np.array([[[.9, .9, .1]]*3, [[.1, .1, .1]]*3])
        fixed = np.array([[0., 0., 0.], [0., .9, .9]])
        p = dict(l=pos, r=np.zeros_like(pos), f=fixed, sl=fixed > 1., sr=fixed > 1.)
        d = dict(status=np.array([['BLOCK', 'BLOCK', 'FREE'], ['FREE', 'BLOCK', 'BLOCK']]))
        pair = a.paired(d, p, np.array([0]), np.array([1]), slice(None))
        self.assertEqual(pair['flips'], 2)
        self.assertEqual(pair['pair']['both'], 2)
        edit = pair['point']['changes']
        self.assertEqual(edit['member']['reverse_two'], 1)
        self.assertEqual(edit['member']['stable_danger_break'], 1)
        self.assertEqual(edit['all_inputs']['reverse_two'], 2)
        self.assertEqual(edit['all_inputs']['stable_break'], 0)
        self.assertEqual(edit['rest']['reverse_two'], 0)

    def test_common_evidence(self):
        m = np.zeros((4, 3, 5, 3))
        m[:2, ..., 0] = 1.
        i, j = np.array([0, 1]), np.array([2, 3])
        vis = np.ones(m.shape[:-1], bool)
        vis[1] = False
        d = dict(delta=m)
        self.assertEqual(a.compare_motion(d, m, i, j, vis),
                         dict(n=1, win=1, tie=0, unavailable=1))
        self.assertEqual(a.compare_motion(d, np.zeros_like(m), i, j, vis)['tie'], 1)
        self.assertIsNone(a.bins(m, m, ~np.ones_like(vis))['mean_m'])

    def test_surface_only(self):
        p = np.array([[[.1]*4]*3, [[.1]*4]*3])
        z = np.zeros((2, 4))
        s = z.copy()
        s[0, 0] = 1.
        vals = dict(l=p, r=p, f=z, sl=s > 0, sr=z > 0)
        d = dict(status=np.array([['BLOCK'] + ['FREE']*3, ['FREE']*4]))
        row = a.paired(d, vals, np.array([0]), np.array([1]), slice(0, 1))
        self.assertEqual(row['pair']['changes']['member']['reverse_two'], 1)
        self.assertEqual(row['point']['both'], 0)
        self.assertEqual(row['tied'], 1)
