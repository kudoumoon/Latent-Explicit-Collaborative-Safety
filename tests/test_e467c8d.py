"""Arithmetic fixtures for the channel diagnostic. No empirical results."""
import unittest
import numpy as np

from experiments.E4_67C8D_channels.measure import (
    coverage, footprint, frozen_scores, peaks, depth_rows, depth_table,
    change_alignment, variants, permutations,
)
from experiments.E4_67C8B_sources.measure import agrees


class TestChannels(unittest.TestCase):
    def test_constant_ties_and_two_peaks(self):
        x = np.zeros((2, 8))
        x[0, [1, 5]] = 1.
        agrees(peaks(x)[0], x[0]/2)
        agrees(peaks(x)[1], .125)

    def test_never_fold_missing_into_far_bin(self):
        h = np.zeros((3, 10))
        h[0, 7] = 1
        h[1, 8] = h[2, 9] = 7
        row = depth_rows(h, np.ones(3, bool), {'pred': h[:, :8]}, 1)
        data = depth_table([row])
        self.assertEqual((data['valid'], data['n']), (1, 3))
        self.assertEqual(data['methods']['pred']['by_bin'], [None]*7+[1.])

    def test_empty_history_retained(self):
        h = np.ones((1, 10))
        fields = {'pred': h[:, :8]}
        rows = [depth_rows(h, np.array([b]), fields, i) for i, b in enumerate([False, True])]
        self.assertEqual(depth_table(rows)['groups'], 1)
        agrees(depth_table(rows)['methods']['pred']['balanced'], .125)

    def test_ignore_inactive_in_extra_permutations(self):
        p = permutations([1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(p['active_1'].tolist(), [2, 1, 0, 3, 4, 5, 6, 7])
        self.assertEqual(len(permutations(np.ones(8))), 8)

    def test_fixed_change_removes_bias(self):
        a = np.tile(np.arange(8.), (390, 1))
        old = dict(r=a, hist=np.eye(8)[np.zeros(390, int)])
        new = dict(r=a+7, hist=np.eye(8)[np.ones(390, int)])
        r = change_alignment(old, new, np.ones(8))
        agrees(r['values']['original'], 0.)
        self.assertEqual(r['changed'], 390)

    def test_modes(self):
        x = np.arange(390*8).reshape(390, 8)
        fields = variants(x, np.ones(8))
        agrees(fields['mean']+fields['residual'], x)
        agrees(fields['spatial'][0], x[13])
        agrees(fields['residual'].sum(1), 0.)

    def test_query_and_joint_relabel(self):
        d = np.ones((34, 2, 8))
        d[:, 0, 3] = 4
        d[1] = 0
        x = np.arange(16.).reshape(2, 8)
        a = frozen_scores(x, x, d, np.ones(34))
        b = frozen_scores(x[:, ::-1], x[:, ::-1], d[:, :, ::-1], np.ones(34))
        agrees(a[2], b[2])
        self.assertEqual(a[1][1], -1)
        self.assertTrue(np.isnan(a[0][1]))

    def test_coverage_counts_once(self):
        d = np.zeros((3, 2, 8))
        d[1:, 0, 5] = 1
        y = dict(labels=np.array(['FREE', 'BLOCK', 'FREE']), count=np.ones((3, 2)))
        q = footprint([(2, coverage(d, y))])
        self.assertEqual((q['rank'], q['address'][5], q['action'][5], q['positive'][5]), (1, 1, 2, 1))
