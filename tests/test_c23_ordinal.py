import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C23_relation import ordinal as o
from wms.review_certificate import Raster


class Prefix(unittest.TestCase):
    def setUp(self):
        # Unsorted edges, duplicated thresholds, shared cells, an empty ray and the origin.
        self.raster = Raster(np.array([0, 1, 2, 1, 3]), np.array([0, 0, 0, 1, 1]),
                             np.array([3., 1., 1., 2., 4.]), 5, 3, np.arange(5) == 4)
        self.edges = [np.flatnonzero(self.raster.pixel == j) for j in range(3)]
        self.cols = np.array([2, 1, 0])

    def test_exact_thresholds_and_union(self):
        for x in (0.5, 1., np.nextafter(1., 2.), 3., 4.):
            for y in (1., 2., 3., 4., np.nextafter(4., 5.)):
                ranges = np.array([x, y, .25])
                code = o.encode(self.raster, self.edges, self.cols, ranges[self.cols])
                self.assertEqual(code.nbytes, 6)
                self.assertEqual(code[0], 0)
                self.assertEqual(code[2], 2*(x > 1.)+(x > 3.))
                actual = o.decode(self.raster, self.edges, self.cols, code, b'a', b'a')
                np.testing.assert_array_equal(actual, self.raster.possible(ranges))

    def test_refuse_invalid_cuts_and_ranges(self):
        for bad in (np.array([1, 0, 0], 'u2'), np.array([0, 0, 1], 'u2'),
                    np.array([0, 0, 4], 'u2'), np.array([0, 0, 0], 'u1')):
            with self.assertRaises(ValueError):
                o.decode(self.raster, self.edges, self.cols, bad, b'a', b'a')
        for invalid in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                o.encode(self.raster, self.edges, self.cols, np.array([.3, .2, invalid]))
        with self.assertRaises(ValueError):
            o.encode(self.raster, [np.arange(65536)], np.array([0]), np.array([1.]))

    def test_context_is_invalidated(self):
        args = [(0., 1.), np.array([4, 0, 1]), self.cols, (.375, .5, .625, .75), 1]
        code = np.zeros(3, 'u2')
        with patch.object(o.retain, 'raster', return_value=(self.raster, self.edges)), \
             patch.object(o.renew, 'grid', return_value=np.zeros((5, 2))):
            stored = o.context(*args)
            self.assertEqual(stored.nbytes, 32)
            changes = []
            for i, new in enumerate(((1., 0.), np.array([4, 0, 2]), self.cols[::-1],
                                     (.25, .5, .625, .75), 2)):
                other = args.copy()
                other[i] = new
                changes.append(o.context(*other))
            with patch.object(o.renew, 'grid', return_value=np.ones((5, 2))):
                changes.append(o.context(*args))
            with patch.object(o.seg.clearance, 'GUARD', .0001):
                changes.append(o.context(*args))
            self.raster.need[0] += 1.
            changes.append(o.context(*args))
            for expected in changes:
                with self.assertRaisesRegex(ValueError, 'stale'):
                    o.decode(self.raster, self.edges, self.cols, code, stored, expected)

    def test_payload_and_arm_isolation(self):
        fake = dict(index=np.arange(1), context=np.zeros((1, 32), 'u1'),
                    ordinal=np.zeros((1, 64), '<u2'), full=np.ones((1, 64), '<f8'),
                    e3=np.ones((1, 16), '<f8'), e3_slots=np.arange(16, dtype='u1')[None])
        self.assertEqual(set(o.arm_data(fake, 'ordinal')), {'ordinal', 'context', 'index'})
        for arm, expected in [('ordinal', 128), ('e3', 144), ('full', 512)]:
            data = o.arm_data(fake, arm)
            self.assertEqual(sum(v.nbytes for k, v in data.items() if k.startswith(arm)), expected)

    def test_raw_projection_and_ordinal_agree(self):
        # Artificial all-wall ranges from 64 fixed addresses. No C23 archive or post layout.
        axis = (0., 1.)
        cols = np.arange(0, 832, 13)
        dist = np.linspace(.15, 1.3, 64)
        ras, per = o.retain.raster(axis)
        counts = o.encode(ras, per, cols, dist-o.seg.clearance.GUARD)
        self.assertEqual(counts.nbytes, 128)
        left = o.decode(ras, per, cols, counts, 11, 11)
        np.testing.assert_array_equal(left, o.raw_possible(ras, cols, dist))

    def test_synthetic_permission_replay_and_charges(self):
        axis = (0., 1.)
        cols = np.arange(0, 832, 13)
        angles = o.seg.b.THETA[cols]
        xy = o.seg.expiry.CAMERA+1.3*np.column_stack((np.sin(angles), np.cos(angles)))
        xyz = np.column_stack((xy, np.ones(64)))
        left = o.seg.possible(axis, cols, xyz)
        small = o.seg.possible(axis, cols[:16], xyz[:16])
        halt = small & ~left
        self.assertTrue(halt.any())
        path = o.seg.necessary(2, .5, .375)
        self.assertTrue((path & left).any())
        start = dict(axes=np.array([[axis]]), initial=np.full((1, 1, 3), 'UNKNOWN'))
        plan = dict(rows=np.array([[0, 0, 2]]), columns=cols[None], t=np.array([.375]),
                    q=np.array([.5]), old=np.array([False]), path=np.packbits(path)[None],
                    halt=np.packbits(halt)[None])
        reply = dict(xyz=xyz[None], state=np.array(['UNKNOWN']))
        data = o.write(start, plan, reply, np.arange(16)[None], 0)
        grants = o.admit(start, plan, data, 0)
        self.assertEqual(grants['mismatch'].item(), 0)
        self.assertFalse(grants['e3'].item())
        self.assertTrue(grants['ordinal'].item() and grants['full'].item())
        states = {tag: o.replay(tag, start, plan, reply['state'], o.arm_data(data, tag),
                                grants[tag], cols[None], xyz[None], 0) for tag in o.BYTES}
        np.testing.assert_array_equal(states['full'], states['ordinal'])
        gap = np.full((1, 1, 3, 4), .1)
        scores, summary = o.score(start, plan, reply['state'], grants, states, gap, np.array(['a']))
        self.assertEqual(summary['policies']['ordinal']['read'], 3*416+2*64)
        self.assertEqual(summary['policies']['e3']['read'], 3*416+64)
        np.testing.assert_array_equal(scores['ordinal_bytes'], [[[0, 0, 128]]])
