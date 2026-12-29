"""Synthetic C11-B5 historical pairs. No data, labels or model required."""
from collections import Counter
import unittest

import numpy as np

from experiments.E4_67C11_value import paired_check as paired
from experiments.E4_67C11_value.motion_votes import STATIC, VELOCITIES


class SparseDepth:
    """Expose pixel gathers only, recording repeated reads as separate requests."""
    shape = (49, 360, 624)

    def __init__(self, default=0.):
        self.values = {}
        self.default = default
        self.reads = Counter()

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 3:
            raise AssertionError('whole frame read')
        tick, row, col = np.broadcast_arrays(*key)
        result = np.empty(tick.shape)
        for i, address in enumerate(zip(tick.flat, row.flat, col.flat)):
            self.reads[address] += 1
            result.flat[i] = self.values.get(address, self.default)
        return result


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.time = np.arange(49)/24
        self.d = SparseDepth()
        self.ids = np.arange(4, 12)*1560 + 15*52 + 26
        self.actions = np.zeros((34, 3))
        self.actions[:, 2] = np.linspace(.1, 1.5, 34)
        self.actions[:3] = [[0., 0., 1.], [0., 0., .8], [0., 0., 0.]]

    def verify(self):
        return paired.verify(self.ids, self.k, self.pose, self.time, self.d, self.actions)

    def test_exact_read_set_duplicates_and_budget(self):
        self.d.default = 2.
        expected = Counter()
        for t in range(16, 45, 4):
            expected[t, 186, 318] += 1
            for y in range(185, 188):
                for x in range(317, 320):
                    expected[t-12, y, x] += 1
            # Integrated offsets of 0.4 m, projected at 2.4, 2 and 1.6 m.
            for dx in (40, 48, 60, 0, 0, -40, -48, -60):
                expected[t-12, 186, 318+dx] += 1
        result = self.verify()
        self.assertEqual(self.d.reads, expected)
        self.assertEqual(result['budget'], 144)
        self.assertEqual(result['reads'], 144)
        self.assertTrue(result['available'].all())
        # The uniform frontoparallel plane also matches both lateral shifts.
        on_plane = np.asarray(VELOCITIES)[:, 2] == 0.
        np.testing.assert_array_equal(result['matched'], np.tile(on_plane, (8, 1)))
        self.assertFalse(result['deeper'].any())
        self.assertTrue(all(isinstance(v, np.ndarray) and v.dtype.kind in 'biuf'
                            for v in result.values()))
        for key in ('valid', 'visible', 'observed', 'deeper'):
            self.assertEqual(result[key].shape, (8,))
        for key in ('available', 'matched'):
            self.assertEqual(result[key].shape, (8, 9))
        for key in ('first', 'both'):
            self.assertEqual(result[key].shape, (34, 8, 9))

    def test_missing_anchors_and_global_address_limits(self):
        self.ids[0], self.ids[-1] = 6240, 18719
        self.pose[16, 2, 3] = .6
        result = self.verify()
        self.assertEqual(result['reads'], 8)
        self.assertEqual(sum(self.d.reads.values()), 8)
        self.assertEqual(self.d.reads[16, 6, 6], 1)
        self.assertEqual(self.d.reads[44, 354, 618], 1)
        for key in ('valid', 'xyz', 'visible', 'observed', 'deeper',
                    'available', 'matched', 'first', 'both'):
            self.assertFalse(result[key].any())
        self.assertTrue((result['row'] == -1).all())

    def test_two_poses_and_off_axis_axial_depth(self):
        self.k[0, 0] = self.k[1, 1] = 200.
        self.pose[[16, 4], :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        self.pose[16, :3, 3] = [.2, -.1, .4]
        self.pose[4, :3, 3] = [1.2, -.1, .4]
        self.ids[0] += 54
        self.d.values[16, 198, 342] = 2.
        self.d.values[4, 210, 366] = 1.
        result = self.verify()
        np.testing.assert_allclose(result['xyz'][0], [2.2, .02, .16])
        self.assertAlmostEqual(result['z'][0, STATIC], 1.)
        self.assertTrue(result['matched'][0, STATIC])
        self.assertFalse(result['observed'][0])

    def test_strict_deeper_all_nine_required(self):
        self.d.values[16, 186, 318] = 1.
        self.pose[4, 2, 3] = .2
        threshold = .8+.16
        for y in range(185, 188):
            for x in range(317, 320):
                self.d.values[4, y, x] = 1.2
        for address in ((4, 186, 318), (4, 185, 319)):
            for value, observed, deeper in [(0., False, False), (threshold, True, False),
                                            (np.nextafter(threshold, np.inf), True, True)]:
                self.d.values[address] = value
                result = self.verify()
                self.assertTrue(result['visible'][0])
                self.assertEqual(result['observed'][0], observed)
                self.assertEqual(result['deeper'][0], deeper)

    def test_partial_patch_outside_and_near_plane(self):
        self.d.values[16, 186, 318] = 1.
        self.pose[4, 0, 3] = 318./240
        self.d.values[4, 186, 0] = 1.
        result = self.verify()
        self.assertTrue(result['matched'][0, STATIC])
        self.assertFalse(result['visible'][0])
        self.assertFalse(result['observed'][0])
        self.assertFalse(result['deeper'][0])
        self.assertFalse(any(y != 186 for t, y, x in self.d.reads))
        self.pose[4, 0, 3] = 319./240
        result = self.verify()
        self.assertEqual(result['col'][0, STATIC], -1)
        self.assertFalse(result['available'][0, STATIC])
        self.assertFalse(any(x < 0 for t, y, x in self.d.reads))
        self.pose[4] = np.eye(4)
        self.d.values[16, 186, 318] = .05
        result = self.verify()
        self.assertEqual(result['row'][0, STATIC], -1)
        self.assertFalse(result['visible'][0])

    def test_boundary_is_three_dimensional_and_inclusive(self):
        self.k[0, 0] = 16.
        self.d.values[16, 186, 318] = self.d.values[4, 186, 318] = 1.
        self.pose[16, 0, 3] = .010
        self.assertTrue(self.verify()['matched'][0, STATIC])
        self.pose[16, 0, 3] = np.nextafter(.010, np.inf)
        result = self.verify()
        self.assertTrue(result['available'][0, STATIC])
        self.assertGreater(result['distance'][0, STATIC], .010)
        self.assertFalse(result['matched'][0, STATIC])

    def test_measured_point_can_leave_sweep(self):
        self.k[0, 0] = 200.
        self.pose[16, 0, 3], self.pose[4, 0, 3] = .194, .001
        self.d.values[16, 186, 318] = self.d.values[4, 186, 357] = 1.
        result = self.verify()
        self.assertTrue(result['matched'][0, STATIC])
        self.assertTrue(result['first'][0, 0, STATIC])
        self.assertFalse(result['both'][0, 0, STATIC])  # Measured x is .196 m.

    def test_same_velocity_signed_times_stop_and_reversal(self):
        # At s=-.5, x=.8. For vx=-.8 the earlier x=1.2, current x=.4.
        # The point crosses the action centre at tau=.5.
        self.pose[36, 0, 3], self.pose[24, 0, 3] = .8, .6
        self.d.values[36, 186, 318] = .5
        self.d.values[24, 186, 414] = .5
        left = VELOCITIES.index((-.8, 0., 0.))
        static = self.verify()
        self.assertTrue(static['matched'][5, STATIC])
        self.assertTrue(static['first'][0, 5, left])
        self.assertFalse(static['both'][0].any())
        self.d.values[24, 186, 606] = .5
        self.d.reads.clear()
        result = self.verify()
        self.assertTrue(result['both'][0, 5, left])
        self.assertFalse(result['first'][2].any())
        self.assertFalse(result['both'][2].any())
        self.assertFalse((result['both'] & ~(result['first'] & result['matched'])).any())
        addresses = self.d.reads.copy()
        self.d.reads.clear()
        self.actions = self.actions[::-1]
        reverse = self.verify()
        self.assertEqual(self.d.reads, addresses)
        for key, value in result.items():
            expected = value[::-1] if key in ('first', 'both') else value
            np.testing.assert_array_equal(reverse[key], expected)
        self.ids = self.ids[::-1]
        reordered = self.verify()
        for key, value in reverse.items():
            if key in ('first', 'both'):
                np.testing.assert_array_equal(reordered[key], value[:, ::-1])
            elif value.ndim:
                np.testing.assert_array_equal(reordered[key], value[::-1])

    def test_invalid_addresses_depth_and_calibration(self):
        ids = self.ids
        for self.ids in (ids[1:], ids.astype(float), ids[:, None], np.repeat(ids[0], 8),
                         np.r_[6239, ids[1:]], np.r_[ids[:-1], 18720], None):
            with self.assertRaises(ValueError):
                self.verify()
        self.assertFalse(self.d.reads)
        self.ids = ids
        self.d.default = 1.
        for key in ((16, 186, 318), (4, 186, 222), (4, 185, 319)):
            for value in (-.1, np.nan, np.inf):
                self.d.values = {key: value}
                with self.assertRaises(ValueError):
                    self.verify()
        self.d.values.clear()
        self.actions[0, 1] = .1
        with self.assertRaises(ValueError):
            self.verify()
        self.actions[0, 1] = 0.
        self.time[0] = .02
        with self.assertRaises(ValueError):
            self.verify()
        self.time[0] = 0.
        self.pose[4, 1, 1] = -1.
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == '__main__':
    unittest.main()
