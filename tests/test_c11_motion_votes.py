"""Synthetic C11-B0 checks. No archive, model, or supervised input."""
import unittest

import numpy as np

from experiments.E4_67C10_evidence import corridor
from experiments.E4_67C11_value import motion_votes as votes
from experiments.E4_67C11_value.ray import VELOCITIES


STATIC = VELOCITIES.index((0., 0., 0.))


class MotionVotesTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[200., 0., 318.], [0., 200., 186.], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.time = np.arange(49)/24
        self.d = np.zeros((49, 360, 624))
        self.center = 15*52 + 26
        self.actions = np.zeros((34, 3))
        self.actions[:, 2] = np.linspace(.1, 1.5, 34)
        self.actions[:3] = [[0., 0., 1.], [0., 0., .8], [0., 0., 0.]]

    def gather(self, ids=None):
        return votes.attributes(self.k, self.pose, self.time, self.d, ids)

    def test_slot_major_gather_and_old_read_boundary(self):
        d = self.d
        d[0, 6, 6], d[4, 186, 318], d[44, 354, 618] = 1., .5, 2.
        d[0, 5, 5] = d[1, 6, 6] = d[47, 6, 6] = 9.
        d[48] = .5
        all_rows = self.gather()
        self.assertEqual(all_rows['x0'].shape, (18720, 9, 3))
        self.assertEqual(all_rows['x0'].dtype, np.float64)
        self.assertEqual(all_rows['state'].shape, (18720, 9))
        self.assertEqual(all_rows['valid'].sum(), 3)
        np.testing.assert_array_equal(all_rows['indices'], np.arange(18720))
        ids = np.array([18719, 0, 1560+self.center], dtype=np.int32)

        class OnlyRequested:
            shape = d.shape

            def __getitem__(self, key):
                if isinstance(key, tuple):
                    np.testing.assert_array_equal(key, [[44, 0, 4], [354, 6, 186], [618, 6, 318]])
                elif key != 48:
                    raise AssertionError('unexpected frame read')
                return d[key]

        subset = votes.attributes(self.k, self.pose, self.time, OnlyRequested(), ids)
        for name in all_rows:
            np.testing.assert_array_equal(subset[name], all_rows[name][ids])
        hits = votes.sweep(all_rows, self.actions)
        self.assertEqual(hits.shape, (34, 18720, 9))
        self.assertEqual(hits.dtype, bool)
        np.testing.assert_array_equal(votes.sweep(subset, self.actions), hits[:, ids])
        self.assertEqual(votes.sweep(self.gather([]), self.actions).shape, (34, 0, 9))

    def test_axial_depth_camera_rotation_and_signed_time(self):
        self.pose[0, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        self.pose[0, :3, 3] = [.2, -.1, .4]
        self.d[0, 198, 342] = 2.
        self.d[44, 186, 318] = .6
        attrs = self.gather([self.center+54, 11*1560+self.center])
        # Local (.24, .12, 2.) becomes (2.2, .02, .16) before propagation.
        np.testing.assert_allclose(attrs['x0'][0], [2.2, .02, .16] + 2*np.array(VELOCITIES))
        np.testing.assert_allclose(attrs['x0'][1], [0., 0., .6] + np.array(VELOCITIES)/6)

    def test_revisit_only_last_and_under_each_velocity(self):
        self.d[0, 186, 318] = 2.
        self.d[24] = 6.  # Intervening depth is not the query.
        self.d[48, 186, 318] = 2.
        self.d[48, 185:188, 477:480] = 2.2
        self.d[48, 186, 158] = 1.8
        state = self.gather([self.center])['state'][0]
        self.assertEqual(state[STATIC], votes.SUPPORT)
        self.assertEqual(state[VELOCITIES.index((.8, 0., 0.))], votes.DEEPER)
        self.assertEqual(state[VELOCITIES.index((-.8, 0., 0.))], votes.OCCLUDED)
        self.assertEqual(state[VELOCITIES.index((.8, 0., -.8))], votes.OUTSIDE)
        self.assertEqual(state[VELOCITIES.index((0., 0., .8))], votes.OCCLUDED)

    def test_revisit_footprint_near_plane_and_3d_support(self):
        def state():
            return self.gather([self.center])['state'][0, STATIC]

        self.d[0, 186, 318] = 1.
        self.d[48, 185:188, 317:320] = 2.
        self.d[48, 185, 317] = 1.+.16
        self.assertEqual(state(), votes.AMBIGUOUS)
        self.d[48, 185, 317] = 0.
        self.assertEqual(state(), votes.INCOMPLETE)
        self.pose[0, 0, 3] = .002  # Exclude 3D support regardless of axial rounding.
        self.d[48, 186, 318] = .99
        self.assertEqual(state(), votes.INCOMPLETE)
        self.d[48, 186, 318] = .98
        self.assertEqual(state(), votes.OCCLUDED)
        self.d[48] = 1.
        self.k[0, 0] = 16.
        self.pose[0, 0, 3] = .010  # Same rounded pixel and axial depth.
        self.assertEqual(state(), votes.SUPPORT)
        self.pose[0, 0, 3] = .011
        self.assertEqual(state(), votes.AMBIGUOUS)
        self.pose[0, 0, 3] = 0.
        self.d[0, 186, 318] = .05
        self.assertEqual(state(), votes.INCOMPLETE)
        self.pose[0, 2, 3] = -.1
        self.assertEqual(state(), votes.OUTSIDE)

    def test_missing_old_depth_cannot_vote(self):
        self.pose[0, 2, 3] = .6
        self.d[48] = .6
        attrs = self.gather([self.center])
        self.assertFalse(attrs['valid'][0])
        self.assertFalse(attrs['x0'].any())
        self.assertTrue((attrs['state'] == votes.INCOMPLETE).all())
        self.assertFalse(votes.sweep(attrs, self.actions).any())

    def test_measured_center_can_leave_sweep_despite_3d_support(self):
        self.pose[0, 0, 3], self.pose[4, 0, 3] = .194, .190
        self.pose[-1, 0, 3] = .000001
        self.d[[0, 4], 186, 318] = 1.
        self.d[48, 186, 356:358] = 1.
        attrs = self.gather([self.center, self.center+1560])
        measured = attrs['measured']
        self.assertEqual(measured.shape, (2, 9, 3))
        self.assertTrue((attrs['state'][:, STATIC] == votes.SUPPORT).all())
        self.assertFalse(measured[attrs['state'] != votes.SUPPORT].any())
        np.testing.assert_allclose(measured[:, STATIC], [[.195001, 0., 1.], [.190001, 0., 1.]])
        before = votes.sweep(attrs, self.actions)
        after = votes.sweep(dict(valid=attrs['valid'], x0=measured), self.actions)
        np.testing.assert_array_equal(before[0, :, STATIC], [True, True])
        np.testing.assert_array_equal(after[0, :, STATIC], [False, True])
        self.assertFalse(after[:, attrs['state'] != votes.SUPPORT].any())

    def test_static_c10_sweep_and_strict_capsule_boundaries(self):
        xyz = np.array([[.195, 0., .6], [.194, 0., .6], [0., 0., .205],
                        [0., 0., .206], [0., .494, .5], [0., -.496, .5],
                        [0., 0., 1.194], [0., 0., 1.196], [0., 0., -.4]])
        attrs = dict(x0=np.broadcast_to(xyz[:, None], (len(xyz), 9, 3)),
                     valid=np.ones(len(xyz), dtype=bool))
        h = votes.sweep(attrs, self.actions)
        np.testing.assert_array_equal(h[0, :, STATIC], [0, 1, 0, 1, 1, 0, 1, 0, 0])
        expected = np.stack(list(corridor.masks(*xyz.T, self.actions)))
        np.testing.assert_array_equal(h[:, :, STATIC], expected)

    def test_simultaneous_crossing_stop_and_zero_relative_speed(self):
        xyz = np.array([[.4, 0., .5], [0., 0., .8], [.4, 0., .9]])
        attrs = dict(x0=np.broadcast_to(xyz[:, None], (3, 9, 3)), valid=np.ones(3, bool))
        with np.errstate(divide='raise', invalid='raise'):
            h = votes.sweep(attrs, self.actions)
        left = VELOCITIES.index((-.8, 0., 0.))
        self.assertTrue(h[0, 0, left])  # Both at (0,0,.5) at half a second.
        self.assertFalse(h[0, 0, VELOCITIES.index((.8, 0., 0.))])
        self.assertFalse(h[0, 2, left])  # Same spatial crossing at different times.
        self.assertFalse(h[1, 1, VELOCITIES.index((0., 0., .8))])
        self.assertFalse(h[2].any())  # Includes an incoming point at -.8 m/s.
        np.testing.assert_array_equal(votes.sweep(attrs, self.actions[::-1]), h[::-1])

    def test_oblique_sweep_against_line_and_endpoint_distances(self):
        rng = np.random.default_rng(67)
        xyz = rng.uniform([-1., -.55, -1.], [1., .55, 1.], size=(18, 9, 3))
        self.actions[:, [0, 2]] = rng.uniform(-1., 1., size=(34, 2))
        self.actions[15] = 0.
        hits = votes.sweep(dict(x0=xyz, valid=np.ones(18, bool)), self.actions)
        for i, (ax, _, az) in enumerate(self.actions):
            for j, (vx, _, vz) in enumerate(VELOCITIES):
                dx, dz = vx-ax, vz-az
                x, y, z = xyz[:, j].T
                end_x, end_z = x+dx, z+dz
                start = np.hypot(x, z)
                distance = np.minimum(start, np.hypot(end_x, end_z))
                # Perpendicular distance from the origin via parallelogram area
                # only when the foot lies strictly between the two endpoints.
                interior = (x*dx + z*dz < 0.) & (end_x*dx + end_z*dz > 0.)
                if interior.any():
                    distance[interior] = abs(x*end_z - z*end_x)[interior] / np.hypot(dx, dz)
                dy = np.maximum(abs(y)-.30, 0.)
                expected = ((np.hypot(distance, dy) < .195) & (np.hypot(start, dy) > .205)
                            & (i != 15))
                np.testing.assert_array_equal(hits[i, :, j], expected)

    def test_invalid_input(self):
        for indices in ([-1], [18720], [[0]], [1.5], [True]):
            with self.assertRaises(ValueError):
                self.gather(indices)
        for value in (-.1, np.nan, np.inf):
            self.d[0, 6, 6] = value
            with self.assertRaises(ValueError):
                self.gather([0])
        attrs = self.gather([1])
        self.actions[0, 1] = .2
        with self.assertRaises(ValueError):
            votes.sweep(attrs, self.actions)
        self.time[0] = .1
        with self.assertRaises(ValueError):
            self.gather([1])


if __name__ == '__main__':
    unittest.main()
