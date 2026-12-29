"""Synthetic probes for C13-C. No benchmark inputs or fitted models."""
import unittest

import numpy as np

from experiments.E4_67C13_applicability import renew as r


class RenewTests(unittest.TestCase):
    def test_sweep_and_reverse(self):
        pts = np.array([[.199, 0., .5], [.198, 0., .5], [0., 0., .10],
                        [0., .51, .5], [.4, 0., 1.], [0., 0., .4]])
        p = dict(xyz=pts, in_scope=np.ones(6, bool), known=np.arange(6) != 5,
                 velocity=np.zeros_like(pts))
        p['velocity'][[2, 4], 0] = [1., -.4]
        s, m, rev, start = r.sweep(p, np.array([0., 0., 1.]))
        np.testing.assert_array_equal(s, [0, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(m, [0, 1, 1, 0, 1, 0])
        np.testing.assert_array_equal(rev, [0, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(start, [0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(r.sweep(p, np.zeros(3))[0], start)

    def test_partition(self):
        old = np.array([[0, 2], [1, 1], [0, 0], [0, 0]])
        term = np.array([[2, 1], [0, 0], [0, 0], [0, 1]])
        actual = r.categories(old, term, np.array([1, 0, 0, 0], bool))
        self.assertEqual(list(actual), list(r.STRATA))
        with self.assertRaises(ValueError):
            r.categories(old, term, np.zeros(4, bool))

    def test_same_point_support_and_opportunities(self):
        # Pair 0 has an unsupported hit and a tied estimate. Pair 1 has
        # a static witness lost to retention and a distinct CV-only entry.
        static = np.repeat(np.array([[1, 1, 1, 0], [1, 0, 0, 0]], bool)[:, None], 2, axis=1)
        cv = np.array([[[1, 0, 0, 0], [0, 1, 1, 0]], [[0, 1, 0, 0], [0, 0, 0, 0]]], bool)
        data = dict(rows=np.array([[0, 34], [68, 102]]), scope=np.ones((4, 4), bool),
                    start=np.zeros((4, 4), bool), valid=np.ones((4, 4), bool),
                    known=np.ones((4, 4), bool),
                    ambiguous=np.zeros((4, 4), bool), retained=np.ones((4, 4), bool),
                    static=static, cv=cv, reverse=cv[:, ::-1], old_count=np.zeros((2, 2), int))
        data['known'][0, 2] = False
        data['ambiguous'][1, 1] = True
        data['retained'][2:, 0] = False
        sets = r.compare(data)
        self.assertEqual(list(data['stratum']), ['shared_terminal', 'neither'])
        np.testing.assert_array_equal(data['gap'][0, 2], [0, 1])
        np.testing.assert_array_equal(data['gap'][1, :, 1], [1, 1, 0])
        np.testing.assert_array_equal(data['reverse_gap'], -data['gap'])
        stats = r.summary(data, sets)['strata']
        shared = stats['all']['same']['shared']
        self.assertEqual([shared[k] for k in ('points', 'unsupported', 'tied', 'unique')],
                         [3, 1, 1, 1])
        self.assertEqual(shared['both_unique']['cv']['points'], [0, 0, 1, 0])
        self.assertEqual(shared['both_known']['cv']['pairs'], [0, 0, 0, 1])
        self.assertEqual(stats['neither']['same']['raw']['both_unique']['cv']['gap'], [0, 0, 1])
        self.assertEqual(stats['neither']['raw']['static'], [0, 0, 0, 1])
        self.assertEqual(stats['neither']['retained']['enter'], [0, 0, 1, 0])
        self.assertEqual(stats['neither']['raw']['enter_without_static'], [1, 0, 0, 0])
        self.assertEqual(stats['neither']['same']['shared']['both_known']['cv']['pairs'],
                         [0, 0, 0, 0])

    def test_native_and_frozen_replay(self):
        geo = dict(K_rgb=np.array([[238., 0., 315.], [0., 238., 183.], [0., 0., 1.]]),
                   camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24,
                   depth_m=np.zeros((49, 360, 624), np.float32), actions_m=np.zeros((34, 3)))
        geo['depth_m'][:, 183, 315] = 1.
        geo['actions_m'][1, 2] = 1.
        p = r.motion.estimates(geo)
        r.verify_points(geo, p)
        edge = np.array([[0, 1, 48, 2440, 1., .801, 1., 0, 1, -.2, 1, 0]])
        keep, hit, old = r.retained(geo, p, edge)
        self.assertTrue(keep[2440] and hit[1, 2440])
        self.assertFalse(old.any())
        with self.assertRaises(ValueError):
            r.retained(geo, p, edge[:0])
        geo['depth_m'][-1, 183, 315] = 1.1
        with self.assertRaises(ValueError):
            r.verify_points(geo, p)
