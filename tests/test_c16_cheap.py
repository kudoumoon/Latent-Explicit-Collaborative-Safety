"""Synthetic rays, paired decisions and oracle accounting. No archived observations."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C16_value import cheap as c


def fixture():
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, :3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    poses[:, 1, 3] = np.linspace(-.3, 0., 5)
    poses[:, 2, 3] = 1.
    axes = np.array([[0., 1.], [1., 0.]])
    ids = c.d.slate(7*26+13)
    depth = np.full((5, 60, 80), 3.)
    depth[0, 30, 40] = .90
    depth[1, 30, 39] = .70
    return depth, poses, axes, c.calibration(), 0, ids


class CheapTest(unittest.TestCase):
    def test_wrong_principal_point_and_missing_axial_depth_stop(self):
        wrong = c.LOW.copy()
        wrong[0, 2] += .5
        with patch.object(c, 'LOW', wrong), self.assertRaises(ValueError):
            c.calibration()
        x = fixture()
        x[0][1, 20, 35] = 0.
        with self.assertRaises(ValueError):
            c.measure(*x)

    def test_native_depth_reprojection_and_strict_threshold(self):
        depth, poses, axes, rays, side, ids = fixture()
        m = c.measure(depth, poses, axes, rays, side, ids)
        np.testing.assert_array_equal(m['coarse'], c.d.coarse(depth, poses, axes[0], ids))
        self.assertEqual(m['full'][0, 0].tolist(), [0, 1, 1])
        self.assertEqual(m['coarse'][1, 3].tolist(), [1, 1, 1])
        self.assertEqual(m['tile'][0, 30*80+40], ids[4])
        mask = np.unpackbits(m['hit_bits'], axis=-1)
        np.testing.assert_array_equal(mask.sum(-1), m['full'])
        # A measured point 0.5 mm inside remains contact. 1.5 mm adds rejection.
        x = rays[30*80+40, 0]
        for offset, expected in ((.0005, 0), (.0015, 1)):
            radius = c.Body.radius-offset
            depth[0, 30, 40] = (.7+np.sqrt((1+x*x)*radius**2-.7**2*x*x))/(1+x*x)
            m = c.measure(depth, poses, axes, rays, side, ids)
            self.assertEqual(m['full'][0, 0, 0], expected)

    def test_regions_and_no_relaxation(self):
        base = np.array([['PASS', 'UNKNOWN', 'PASS'], ['REJECT', 'PASS', 'PASS']])
        full = np.zeros((5, 2, 3), int)
        local = np.zeros((5, 9, 3), int)
        full[0, 1, 1:] = 1
        full[0, 0, 2] = local[0, 3, 2] = 1
        full[1, 0, 1:] = local[1, 4, 1:] = 1
        full[2, 0, 0] = 1
        v = dict(zip(c.METHODS, c.decide(base, 0, full, local), strict=True))
        self.assertTrue((v['both_8'][1] == 'REJECT').all())
        np.testing.assert_array_equal(v['wide_8'][1], base[1])
        np.testing.assert_array_equal(v['anchor_8'], base)
        self.assertEqual(v['nine_8'][0].tolist(), ['PASS', 'UNKNOWN', 'REJECT'])
        self.assertEqual(v['anchor_8_12'][0].tolist(), ['PASS', 'REJECT', 'REJECT'])
        self.assertTrue((v['wide_8_12'][0] == 'REJECT').all())

    def test_tie_priority_and_global_shared_choice(self):
        coarse = np.zeros((9, 3), int)
        coarse[2] = [0, 0, 99]
        coarse[0] = [0, 1, 1]
        coarse[1] = [1, 1, 1]
        passed = np.array([False, True, True])
        top = c.tied(coarse, passed)
        self.assertEqual(top.nonzero()[0].tolist(), [0, 1])
        self.assertTrue(c.tied(coarse, np.zeros(3, bool)).all())
        missed = np.ones((1, 2, 3), bool)
        count = np.zeros((1, 9, 3), int)
        # Abstract incompatible action supports exercise the per-history bound.
        count[0, 0, 0] = count[0, 1, 1] = count[0, 2, 2] = 1
        scan = dict(count=count, top=top[None])
        geometry = np.full(missed.shape, 'PASS', dtype='U7')
        geometry[0, 0, 0] = 'REJECT'
        result = c.opportunities(missed, np.array([0]), scan, geometry)
        self.assertEqual(result['actions'], dict(other_side=3, outside_nine=0, outside_top=1,
                                                 possible_gain=1, possible_loss=1, forced_fix=0))
        self.assertEqual((result['nine_union'], result['shared_nine_max']), (3, 1))
        self.assertEqual((result['top_union'], result['shared_top_max']), (2, 1))

    def test_scan_matches_frozen_picks_and_detects_corruption(self):
        depth, poses, axes, rays, side, ids = fixture()
        m = c.measure(depth, poses, axes, rays, side, ids)
        base = np.full((2, 3), 'PASS', dtype='U7')
        scores = np.zeros((3, 9))
        picks = c.d.select(ids, m['coarse'], base[side] == 'PASS', scores)
        row = dict(side=side, base=base, ids=ids, picks=picks, coarse=m['coarse'],
                   affinity=scores, axis=axes[side], pose=poses[0])
        a = {k: np.array([v]) for k, v in row.items()}
        image = np.full((480, 832), 3.)
        image[240, 420] = .90
        with patch.object(c.d, 'N', 1), patch.object(c.d.Archive, 'numeric',
                                                      return_value={'fresh': image}):
            replies = c.d.reread(c.d.Archive, a)
            scan = c.diagnostic(c.d.Archive, a, replies)
            self.assertEqual(scan['count'][0, 4].tolist(), [0, 1, 1])
            for decision in (a, m):
                self.assertNotIn('truth', decision)
            y = dict(truth=np.array([[['CONTACT', 'PENETRATION', 'FREE'], ['FREE']*3]]),
                     group=np.array([0]))
            low = dict(base=a['base'], side=a['side'],
                       verdict=c.decide(base, side, m['full'], m['coarse'])[None])
            report = c.summary(y, low, scan, replies)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report['D_union'], 1)
            self.assertEqual(report['scan9']['normal_reject'], 1)
            replies['count'][0, 0, 0] += 1
            with self.assertRaises(ValueError):
                c.diagnostic(c.d.Archive, a, replies)


if __name__ == '__main__':
    unittest.main()
