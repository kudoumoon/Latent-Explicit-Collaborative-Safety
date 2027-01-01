"""Synthetic M48 scoring tests. No observations, trained weights or replay files."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import material_relation_score as s


class MaterialRelationScore(unittest.TestCase):
    def test_history_time_centering_and_directed_pairs(self):
        hist = np.array([0, 0, 0, 1])
        error = np.arange(36, dtype=float).reshape(4, 3, 3)
        error[3] *= -3
        rows = s.decompose(error, hist, 2)
        for h in (0, 1):
            values = error[hist == h]
            diff = values[None]-values[:, None]
            np.testing.assert_allclose(rows[h, :, 0], .5*(diff**2).sum(-1).mean((0, 1)))
            np.testing.assert_allclose(rows[h, :, 1], (values**2).sum(-1).mean(0))
            np.testing.assert_allclose(rows[h, :, 2], (values.mean(0)**2).sum(-1))
        self.assertTrue((rows[1, :, 0] == 0).all())
        with self.assertRaisesRegex(ValueError, 'coverage'):
            s.decompose(error, hist, 3)
        error[0, 1, 1] = np.inf
        with self.assertRaisesRegex(ValueError, 'coverage'):
            s.decompose(error, hist, 2)

    def test_equal_components_and_unequal_site_counts(self):
        values = np.broadcast_to(np.array([1., 3., 6.])[:, None, None], (3, 3, 3))
        report = s.summarize(values, np.array([1, 1, 7]), np.array([1, 2, 3]),
                             dict(all=np.ones(3, bool)), np.array([3., 6., 9.]))
        self.assertEqual(report['by_component']['1']['relative'], 2.)
        self.assertEqual(report['macro']['relative'], 4.)
        self.assertAlmostEqual(report['all']['relative'], 10./3.)
        self.assertEqual(report['all']['clearance_mm'], 7.)

    def test_primary_strict_jackknife(self):
        def entry(v):
            return dict(by_component={str(i): dict(relative=f) for i, f in enumerate(v)})
        metrics = dict(hy_relative=entry([2.]*11), hy_joint=entry([3.]*11),
                       hy_absolute=entry([2.]*10+[4.]), hy_centroid=entry([1.]*10+[14.]))
        rows = s.primary(metrics)
        self.assertTrue(rows['hy_joint']['stable'])
        self.assertEqual(rows['hy_joint']['delta'], -1.)
        self.assertLess(rows['hy_absolute']['delta'], 0.)
        self.assertEqual(rows['hy_absolute']['leave_one']['10'], 0.)
        self.assertFalse(rows['hy_absolute']['stable'])
        self.assertEqual(rows['hy_centroid']['leave_one']['10'], 1.)
        self.assertFalse(rows['hy_centroid']['stable'])

    def test_motion_precedence(self):
        rigid = np.broadcast_to(np.eye(4)[:3], (4, 3, 3, 4)).copy()
        rigid[1, 1, 0, 3] = 1.e-6
        rigid[2:, 0, 2, 3] = -.2
        rigid[3, 1, :2, :2] = [[0., 1.], [-1., 0.]]
        result = s.motion_groups(rigid)
        self.assertEqual(result['static'].tolist(), [True, True, False, False])
        self.assertEqual(result['translation'].tolist(), [False, False, True, False])
        self.assertEqual(result['rotating'].tolist(), [False, False, False, True])

    def test_clearance_only_scores_active_sites(self):
        gap = np.array([[[-.005, 0.], [.006, 0.], [0., 0.]]])
        hi = np.broadcast_to([.002, np.nan], gap.shape)
        mask = np.array([[True, False]])
        np.testing.assert_allclose(s.clearance_errors(gap, -hi, hi, mask), [7./3.])
        with self.assertRaisesRegex(ValueError, 'intervals'):
            s.clearance_errors(gap, -hi, hi, ~mask)

    def test_replay_roster_and_bounds(self):
        names = [f'{a}_{m}_{t}' for a in s.ARMS for m in s.MODES for t in s.stages(a)]
        controls = [f'{a}_mirror_{t}' for a in s.ARMS for t in ('pre', 'post')]
        z = dict(ids=np.arange(162), valid=np.ones((162, 1560), bool),
                 fold=np.arange(162) % 4, action=np.zeros((162, 34, 3)))
        for name in names+controls:
            z[name] = np.zeros((162, 34), bool)
            z[name+'_risk'] = np.zeros((162, 34))
            z[name+'_pick'] = np.full((162, 34), -1)
        self.assertEqual(len(s.predictions(z, z, names)[1]), 39)
        with self.assertRaisesRegex(ValueError, 'roster'):
            s.predictions(z, z, names[:-1]+names[:1])
        with self.assertRaisesRegex(ValueError, 'M46'):
            s.predictions(z, dict(z, ids=z['ids'][::-1]), names)
        z['hy_relative_geo'][0, 1] = True
        with self.assertRaisesRegex(ValueError, 'bound'):
            s.predictions(z, z, names)

    def test_control_assignments(self):
        pairs = list(s.comparisons())
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertIn(('hy_relative_pre', 'hy_mirror_pre'), pairs)
        self.assertIn(('geometry_absolute_post', 'geometry_mirror_post'), pairs)
        self.assertIn(('shifted_centroid_post', 'm23_shifted'), pairs)
        self.assertIn(('hy_relative_wrong', 'hy_relative_post'), pairs)

    def test_truth_coordinates_and_joint_replay(self):
        mask = np.zeros((39, 1560), bool)
        mask[:, :2] = True
        point = np.zeros((*mask.shape, 3))
        point[:, :2, 0] = [-1., 1.]
        rigid = np.broadcast_to(np.eye(4)[:3], (39, 3, 3, 4)).copy()
        rigid[:16, :, :2, :2] = [[0., 1.], [-1., 0.]]
        rigid[16:26, :, 0, 3] = .5
        past = np.zeros((39, 3, 1560, 3))
        past[:, :, :2] = (point[:, None, :2] @ rigid[..., :3].swapaxes(-1, -2)
                           + rigid[:, :, None, :, 3])
        label = np.zeros((39, 34), bool)
        comp = np.arange(39) % 11
        score = dict(rigid=rigid, component=comp, code=label, contact=label)
        arrays = dict(ids=np.arange(162), fold=np.arange(162) % 4,
                      component=comp, y=label, contact=label)
        zeros = np.broadcast_to(0., (39, 34, 1560))
        loc = dict(masks_active=mask, lower_m=zeros, upper_m=zeros)
        motion = np.broadcast_to(np.float32(0.), (162, 3, 1560, 3))
        fit = {f'{a}_{m}': motion for a in s.ARMS for m in ('joint', *s.MODES)}
        fit.update(ids=arrays['ids'], fold=arrays['fold'])
        obj = dict(mask=mask, past=past)
        view = SimpleNamespace(point=point, plane=None, action=None)
        with patch.object(s.base.sc, 'sweep', return_value=zeros):
            result, drift = s.material(arrays, fit, fit, loc, obj, score, view)
            self.assertEqual(len(result), 12)
            self.assertEqual(max(drift.values()), 0.)
            self.assertEqual(result['hy_joint']['translation']['centroid'], .25)
            self.assertEqual(result['hy_joint']['translation']['relative'], 0.)
            self.assertEqual(result['hy_joint']['rotating']['relative'], 2.)
            self.assertEqual(result['hy_joint']['static']['absolute'], 0.)
            past[0, 0, 0, 0] += .1
            with self.assertRaisesRegex(ValueError, 'coordinates'):
                s.material(arrays, fit, fit, loc, obj, score, view)

    def test_pair_subsets_require_both_histories(self):
        ids = np.arange(162)
        pairs = np.array([(i, j, int(k >= 86)) for k, (i, j) in enumerate(
            [(1, 2)]*169+[(80, 81)]*180)])
        y = np.zeros((162, 34), bool)
        y[[1, 80], :2] = True
        owner = dict(ids=ids, y=y, contact=np.zeros_like(y), component=ids//10, linked=ids<73)
        a = dict(ids=ids, action=np.zeros((162, 34, 3)), rotating=ids[:39] < 2,
                 static=ids[:39] >= 2, translation=np.zeros(39, bool))
        for name, ref in s.comparisons():
            a[name] = a[ref] = y
            a[name+'_risk'] = y.astype(float)
        a['hy_relative_post'] = y.copy()
        a['hy_relative_post'][1, 0] = False
        delta = s.changes(a, owner, dict(pairs=pairs, ids=ids))
        row = delta['hy_relative_post__hy_mirror_post']['result']
        self.assertEqual(row['rotating_original']['new_errors']['danger'], 1)
        self.assertEqual(row['rotating_original']['pairs'], 0)
        self.assertEqual(row['f3_original']['broken_pairs'], 86)


if __name__ == '__main__':
    unittest.main()
