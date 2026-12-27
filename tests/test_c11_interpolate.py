"""Synthetic C11-B7 probes with independently counted historical reads."""
from collections import Counter
import unittest

import numpy as np

from experiments.E4_67C11_value import interpolate as interp
from experiments.E4_67C11_value import motion_votes, paired_check


class SparseDepth:
    shape = (49, 360, 624)

    def __init__(self):
        self.values = {}
        self.reads = Counter()

    def __getitem__(self, key):
        tick, row, col = np.broadcast_arrays(*key)
        result = np.empty(tick.shape)
        for i, address in enumerate(zip(tick.flat, row.flat, col.flat)):
            if not all(0 <= v < n for v, n in zip(address, self.shape)):
                raise AssertionError('invalid pixel')
            self.reads[address] += 1
            result.flat[i] = self.values.get(address, 0.)
        return result


class InterpolateTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[270., 0., 318.], [0., 270., 186.], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.time = np.arange(49)/24
        self.actions = np.zeros((34, 3))
        self.actions[:3] = [[1.6, 0., 1.], [-1.6, 0., 1.], [1.406, 0., 1.]]
        self.track()

    def track(self, step=36):
        """A 1 m deep strip. The early nomination is one tile lower."""
        self.d = SparseDepth()
        self.later, self.earlier = [], []
        expected = Counter()
        for t in range(16, 45, 4):
            u, m = t-12, t-6
            x = 318 + (t//4-6)*step
            old = x-3*step
            shift = 3*step//2
            self.later.append(t//4*1560 + 15*52 + x//12)
            self.earlier.append(u//4*1560 + 16*52 + old//12)
            self.d.values[t, 186, x] = self.d.values[u, 198, old] = 1.
            self.d.values[u, 186, old] = 1.
            expected[t, 186, x] += 1
            expected[u, 198, old] += 1
            expected[u, 186, old] += 2  # Grid and continuous coincide at |step|=36.
            for y in range(185, 188):
                for c in range(x-1, x+2):
                    self.d.values[u, y, c] = 2.
                    expected[u, y, c] += 1
            for offset, depth in ((-shift, 1.), (shift, 1.1), (0, 2.)):
                self.d.values[m, 186, x+offset] = depth
                expected[m, 186, x+offset] += 2 if offset else 1
        return expected

    def verify(self):
        self.d.reads.clear()
        result = interp.verify(self.later, self.earlier, self.k, self.pose, self.time,
                               self.d, self.actions)
        self.assertEqual(result['reads'], sum(self.d.reads.values()))
        self.assertEqual(result['reads'], result['reads_slot'].sum())
        self.assertLessEqual(result['reads'], 144)
        return result

    def test_reflected_motion_exact_budget_and_shared_static(self):
        for sign in (1, -1):
            expected = self.track(36*sign)
            result = self.verify()
            self.assertEqual(self.d.reads, expected)
            self.assertEqual(result['reads'], 144)
            self.assertEqual(result['budget'], 144)
            self.assertTrue(all(isinstance(v, np.ndarray) and v.dtype.kind in 'biuf'
                                for v in result.values()))
            self.assertTrue(result['deeper'].all())
            self.assertTrue(result['locked'].all())
            self.assertTrue(result['quant_same'].all())
            self.assertFalse(result['early_same'].any())
            np.testing.assert_allclose(result['height_gap'], 12/270)
            np.testing.assert_allclose(result['velocity'], np.tile([sign*.8, 0., 0.], (8, 2, 1)))
            self.assertTrue(result['available'].all())
            np.testing.assert_array_equal(result['accepted'], np.tile([1, 0, 0], (8, 2, 1)))
            self.assertEqual(result['both'].shape, (34, 8, 2))
            self.assertTrue(result['both'][int(sign < 0)].all())
            self.assertFalse(result['both'][int(sign > 0)].any())
            self.assertFalse(result['both'][3:].any())

    def test_rotated_earlier_camera_and_axial_motion(self):
        # The same image displacements describe motion along query z after
        # a 90 degree rotation of the earlier and intermediate cameras.
        self.pose[16, :3, 3] = [72/270, .1, 0.]
        self.pose[[4, 10], :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        self.pose[[4, 10], :3, 3] = [-1., .1, 1.4-180/270]
        result = self.verify()
        np.testing.assert_allclose(result['xyz'][0], [0., .1, 1.])
        np.testing.assert_allclose(result['q_u'][0], [0., .1, 1.4])
        np.testing.assert_allclose(result['velocity'][0], [[0., 0., -.8]]*2)
        np.testing.assert_array_equal(result['col'][0], [[192, 300, 246]]*2)
        np.testing.assert_array_equal(result['accepted'][0], [[True, False, False]]*2)
        self.later.reverse()
        self.earlier.reverse()
        reverse = self.verify()
        for key, value in result.items():
            if key == 'both':
                np.testing.assert_array_equal(reverse[key], value[:, ::-1])
            elif value.ndim:
                np.testing.assert_array_equal(reverse[key], value[::-1])

    def test_independent_locks_and_midpoint_does_not_change_sweep(self):
        self.track(24)
        result = self.verify()
        np.testing.assert_allclose(result['velocity'][:, 0, 0], 8/15)
        np.testing.assert_allclose(result['velocity'][:, 1, 0], .8)
        self.assertTrue(result['locked'][:, 0].all())
        self.assertFalse(result['locked'][:, 1].any())
        self.assertFalse(result['available'][:, 1].any())
        self.assertEqual(result['reads'], 8*16)
        # For t=16, x=270, the two endpoint pixels are 198 and 162.
        self.d.values[4, 186, 198] = 0.
        self.d.values[4, 186, 162] = 1.
        one = self.verify()
        np.testing.assert_array_equal(one['locked'][0], [False, True])
        self.assertEqual(self.d.reads[10, 186, 234], 0)
        self.assertEqual(self.d.reads[10, 186, 216], 1)
        self.assertFalse(one['available'][0, 1, 0])
        self.assertFalse(one['accepted'][0, 1, 0])
        self.d.values[10, 186, 216] = 1.
        changed = self.verify()
        self.assertTrue(changed['accepted'][0, 1, 0])
        for key in ('velocity', 'locked', 'both'):
            np.testing.assert_array_equal(changed[key], one[key])

    def test_missing_anchor_or_patch_and_no_replacement(self):
        self.d.values[16, 186, 246] = 0.
        self.d.values[8, 198, 174] = 0.
        self.d.values[12, 185, 317] = 0.
        self.d.values[16, 186, 354] = 1.+.16
        result = self.verify()
        np.testing.assert_array_equal(result['pair_valid'][:4], [0, 0, 1, 1])
        self.assertFalse(result['zero_speed'][:2].any())
        self.assertFalse(result['locked'][:4].any())
        np.testing.assert_array_equal(result['reads_slot'][:4], [2, 11, 13, 13])
        self.assertFalse(result['available'][:4].any())
        self.assertFalse(result['both'][:, :4].any())
        b5 = paired_check.verify(self.later, self.k, self.pose, self.time, self.d, self.actions)
        for key in ('valid', 'visible', 'observed', 'deeper', 'xyz'):
            np.testing.assert_array_equal(result[key], b5[key])
        self.d.values.clear()
        empty = self.verify()
        self.assertEqual(empty['reads'], 16)
        self.assertFalse(empty['pair_valid'].any())
        self.assertFalse(empty['quant_same'].any())

    def test_zero_speed_cannot_manufacture_grid_lock(self):
        self.earlier[0] += 9  # Same x,z at a different height.
        self.d.values[4, 198, 246] = 1.
        self.d.values[4, 186, 354] = 1.
        result = self.verify()
        self.assertTrue(result['zero_speed'][0])
        self.assertTrue(result['deeper'][0])
        self.assertFalse(result['locked'][0].any())
        self.assertFalse(any(t == 10 for t, _, _ in self.d.reads))
        # Equal squared distances between axial and diagonal velocities.
        index = interp._nearest(np.array([[.4, 0., .8], [-.4, 0., .8]]))
        np.testing.assert_array_equal(index, [5, 2])

    def test_outside_and_coincident_pixels(self):
        self.pose[4, 1, 3] = 1.
        self.earlier[1] -= 52
        result = self.verify()
        self.assertFalse(result['quant_same'][0])
        self.assertFalse(result['endpoint_available'][0].any())
        self.assertEqual(result['reads_slot'][0], 2)
        self.assertTrue(result['early_same'][1].all())
        self.assertEqual(self.d.reads[8, 186, 174], 3)
        self.assertFalse(any(t == 10 for t, _, _ in self.d.reads))

    def test_endpoint_measurement_can_move_second_sweep_outside(self):
        self.assertTrue(self.verify()['both'][2, 0].all())
        self.d.values[4, 186, 138] = .994
        changed = self.verify()
        self.assertTrue(changed['locked'][0].all())
        self.assertFalse(changed['both'][2, 0].any())
        # Axial error alone is below 1 cm, but the off-axis 3D error is larger.
        self.d.values[4, 186, 138] = .991
        far = self.verify()
        self.assertTrue((far['endpoint_distance'][0] > .010).all())
        self.assertFalse(far['locked'][0].any())

    def test_grid_sweep_matches_b0_and_action_reversal(self):
        rng = np.random.default_rng(67)
        xyz = rng.uniform([-1., -.55, -1.], [1., .55, 1.], size=(60, 9, 3))
        xyz[:4, :, :] = np.array([[.195, 0., 1.], [.194, 0., 1.],
                                  [0., 0., .205], [0., 0., .206]])[:, None]
        valid = rng.random(60) > .1
        actions = self.actions.copy()
        actions[3:33, [0, 2]] = rng.uniform(-1., 1., (30, 2))
        actions[3:5] = [[0., 0., .8], [0., 0., 1.]]
        expected = motion_votes.sweep(dict(x0=xyz, valid=valid), actions)
        grid = np.broadcast_to(motion_votes.VELOCITIES, xyz.shape)
        with np.errstate(divide='raise', invalid='raise'):
            actual = interp.sweep(xyz, grid, np.broadcast_to(valid[:, None], (60, 9)), actions)
        np.testing.assert_array_equal(actual, expected)
        result = self.verify()
        self.actions = self.actions[::-1]
        reverse = self.verify()
        for key, value in result.items():
            np.testing.assert_array_equal(reverse[key], value[::-1] if key == 'both' else value)

    def test_invalid_input(self):
        self.earlier.reverse()
        with self.assertRaises(ValueError):
            self.verify()
        self.assertFalse(self.d.reads)
        self.earlier.reverse()
        self.d.values[10, 186, 192] = np.nan
        with self.assertRaises(ValueError):
            self.verify()
        self.d.values[10, 186, 192] = 1.
        self.actions[0, 1] = .1
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == '__main__':
    unittest.main()
