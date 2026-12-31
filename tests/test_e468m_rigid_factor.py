import unittest

import numpy as np

from experiments.E4_68M_relations import rigid_factor as rf


class RigidFactor(unittest.TestCase):
    def setUp(self):
        self.panel = dict(masks_active=np.array([[1, 0, 1], [1, 0, 0]], bool),
                          row=np.array([0, 0, 1]), site=np.array([0, 2, 0]),
                          label=np.array([[1, 0], [-1, 0], [0, -1]]),
                          code=np.array([[2, 0], [0, 0]]),
                          contact=np.array([[0, 0], [0, 1]], bool),
                          swap=np.array([[0, 0, 1, 0]]))
        support = np.zeros((2, 2, 3), np.float32)
        support[0, 0, 1] = .8
        support[0, 1, 0] = .5
        self.row = dict(rigid_support=support, source=np.zeros((2, 3), np.float32),
                        rigid_weight=np.full(2, 10.), rigid_bias=np.full(2, -6.))
        self.row['rigid_activity'] = rf.sigmoid(10.*support.max(-1).astype(float)-6.)
        self.gap = np.array([[-.002, -.001], [.4, .3], [.4, .1]])

    def test_identity_background_and_calibration(self):
        p, bit = rf.substitute(self.panel, self.row, self.gap)
        np.testing.assert_array_equal(bit, [[1, 0], [0, 0], [0, 0]])
        self.assertAlmostEqual(float(p['keep'][0, 0, 0]), .8)
        self.assertEqual(p['member'][0, 0, 0], .5)
        self.assertEqual(p['unit'][0, 0, 0], 1.)
        for arm, alarms, decisive in [('keep', 1, 0), ('member', 0, 0), ('unit', 1, 1)]:
            active = rf.calibration(self.row, p[arm])
            score = rf.measurements(self.panel, active)
            self.assertEqual((score['swap'], score['active_decisive']), (alarms, decisive))
        np.testing.assert_array_equal(self.row['rigid_support'][0, 0], np.array([0,.8,0], np.float32))

    def test_unknown_survives_removing_positive(self):
        self.gap[1, 0] = -.1
        p, bit = rf.substitute(self.panel, self.row, self.gap)
        self.assertEqual(bit[1, 0], 1)
        self.assertEqual(p['unit'][2, 0, 0], 1.)
        self.assertEqual(rf.measurements(self.panel, p['unit'])['active_decisive'], 0)

    def test_missing_member_fit_disqualifies_history(self):
        self.gap[2] = np.nan
        p, bit = rf.substitute(self.panel, self.row, self.gap)
        np.testing.assert_array_equal(bit[2], [-1, -1])
        for key in p:
            classified = rf.calibration(self.row, p[key])
            self.assertTrue(np.isnan(classified[:, 1]).all())
            stats = rf.measurements(self.panel, p[key])
            self.assertEqual(stats['unavailable'], [0, 0, 1, 1, 1])
            self.assertEqual(stats['swap'], 0)
            self.assertEqual(stats['contact_false'], 0)

    def test_baseline_and_frozen_intercept(self):
        p, _ = rf.substitute(self.panel, self.row, None)
        values = rf.calibration(self.row, p['keep'])
        np.testing.assert_array_equal(values[0], self.row['rigid_activity'])
        self.assertGreater(values[1, 0, 0], 0.)

    def test_uniform_fit_on_available_and_singular(self):
        xyz = np.array([[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]]])
        delta = np.zeros((1, 3, 4, 3))
        delta[0, :, 3, 0] = 3.
        available = np.ones((1, 3, 4), bool)
        active = np.array([[1, 1, 1, 0]], bool)
        actions = np.array([[[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]]])
        full = rf.refit(xyz, delta, available, active, actions)[1]
        q = available & active[:, None]
        gaps, poses, spectrum = rf.refit(xyz, delta, q, active, actions)
        self.assertFalse(np.allclose(poses, full))
        self.assertTrue(np.isfinite(gaps).all())
        self.assertTrue((spectrum[..., 1] > 0).all())
        moved = rf.transform(xyz[0, :3], np.repeat(poses, 3, 0))
        np.testing.assert_allclose(moved[:, 0], xyz[0, :3], atol=1.e-12)
        q[0, 2, 1] = False
        gaps, poses, _ = rf.refit(xyz, delta, q, active, actions)
        self.assertTrue(np.isnan(gaps).all())
        self.assertTrue(np.isnan(poses[:, 2]).all())

    def test_three_seed_replay_and_true_member_projections(self):
        x = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
        xyz = np.stack((x, x))
        bank = np.array([[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]])
        action = np.stack((bank, bank))
        mask = np.ones((2, 3), bool)
        avail = np.ones((2, 3, 3), bool)
        motion = np.zeros((2, 3, 3, 3))
        gap, pose, _ = rf.refit(xyz, motion, avail, mask, action)
        label = (gap < -.001).astype(np.int8)
        support = label.reshape(2, 3, 3).transpose(0, 2, 1).astype(np.float32)*.5
        base = rf.sigmoid(10.*support.max(-1).astype(float)-4.)
        empty = rf.sigmoid(np.full_like(base, -4.))
        reference = np.stack((base, base, empty))[None]
        h, s = np.where(mask)
        panel = dict(self.panel, masks_active=mask, row=h, site=s,
                     truth_affine=pose, nearest_affine=pose, truth_gap=gap, nearest_gap=gap,
                     label=label, stable=np.zeros((1, 2, 3)), activity_reference=reference,
                     stable_reference=reference, code=np.array([[2, 0, 0], [0, 0, 0]]),
                     contact=np.zeros((2, 3), bool))
        row = dict(self.row, rigid_support=support, available=avail, point_motion=motion,
                   past=motion, rigid_activity=base, rigid_bias=np.full(2, -4.))
        data = rf.one_seed(panel, xyz, action, row, 0)
        methods, local = rf.summarize(panel, {k: np.stack([v]*3) for k,v in data.items()})
        self.assertEqual(methods['learned']['keep_stable']['active_decisive'], 1)
        self.assertEqual(local['uniform_member']['missed'], 0)
        self.assertEqual(local['truth']['mae_m'], [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
