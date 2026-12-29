import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68D_update import dynamic as d


class TestDynamicReplay(unittest.TestCase):
    def test_local_evidence_preserves_unobserved_rays(self):
        event = d.local_change(np.array([21, 22, 23, 24, 25]), np.ones(5),
                               np.array([24, 23, 22, 25, 27]),
                               np.array([2., 1., .8, 1.+1.e-8, 2.]))
        np.testing.assert_array_equal(event, ['missing', 'occluded', 'same', 'refuted', 'same'])
        for cols, depth in [([21, 21], [1., 1.]), ([21], [np.nan])]:
            with self.assertRaises(ValueError):
                d.local_change(np.array([21]), np.ones(1), np.array(cols), np.array(depth))

    def test_purchase_order_does_not_read_depth(self):
        pool = np.arange(0, 832, 2)
        ordered = d.subsets(pool, d.THETA[22])
        self.assertEqual(ordered['near16'][0], 11)
        for kind in ('near', 'spread'):
            np.testing.assert_array_equal(ordered[kind+'16'], ordered[kind+'64'][:16])
        for k, idx in ordered.items():
            self.assertEqual(len(np.unique(idx)), len(idx))
            self.assertTrue(k.endswith(str(len(idx))))
        with self.assertRaises(ValueError):
            d.subsets(np.zeros(416, int), 0.)

    def test_motion_estimate_only_from_measured_edge(self):
        old = np.array([[.80, 0.]])
        axis = np.array([1., 0.])
        for sign in (-1, 0, 1):
            new = old + np.array([.05*sign, 0.])
            speed, hit = d.forecast(axis, .6, .625, .5, old, new)
            self.assertAlmostEqual(speed, sign*.1)
            self.assertEqual(hit, sign < 0)
        self.assertEqual(d.forecast(axis, .6, .625, .5, old, np.array([[2., 2.]])),
                         (None, None))
        with self.assertRaises(ValueError):
            d.forecast(axis, .6, .625, .7, old, old)

    def test_a_material_witness_can_move_out(self):
        xy = np.array([.75, 0.])
        body = np.array([.6, 0.])
        self.assertEqual(d.track(xy, np.zeros(2), body, 1., .5), (1, 1))
        self.assertEqual(d.track(xy, np.array([.1, 0.]), body, 1., .5), (0, 0))

    def test_same_input_different_outcome(self):
        samples = np.array([[[1.], [1.]], [[1.], [1.]], [[2.], [2.]]])
        danger = np.array([[True, False], [False, False], [False, True]])
        np.testing.assert_array_equal(d.ambiguity(samples, danger),
                                      [[True, False], [True, False], [False, False]])

    def test_old_alarm_never_becomes_a_certificate(self):
        cols = np.array([22, 23])
        old = d.CAMERA + np.column_stack((np.sin(d.THETA[cols]), np.cos(d.THETA[cols])))
        active = np.array([False, True])
        info = dict(decision=.625, acquired=.5, prefix=1, length=.6, old_points=2,
                    nearest_col=22)
        job = (info, np.array([0., 1.]), cols, old, np.ones(2, bool), active, {})
        with patch.object(d.seg, 'possible', return_value=np.array([True, False])), \
                patch.object(d.seg, 'necessary', return_value=np.ones(2, bool)):
            one = d.predict(job, cols[:1], np.array([3.]))
            both = d.predict(job, cols, np.array([3., 3.]))
        self.assertEqual((one['refuted'], one['missing']), (1, 1))
        self.assertEqual((one['keep'], one['retire_local'], one['retire_all']), (1, 1, 0))
        self.assertEqual((both['keep'], both['retire_local'], both['retire_all']), (1, 0, 0))
        self.assertEqual((one['fresh'], one['carry']), ('UNKNOWN', 'PASS'))
        self.assertEqual((both['fresh'], both['carry']), ('UNKNOWN', 'PASS'))


if __name__ == '__main__':
    unittest.main()
