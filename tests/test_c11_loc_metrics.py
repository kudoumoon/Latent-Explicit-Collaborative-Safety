import json
import unittest

import numpy as np

from experiments.E4_67C11_value.loc_metrics import summarize


def fixture(n=6):
    scores = np.zeros((n, 18720), dtype=np.float64)
    return (scores, np.zeros_like(scores, dtype=bool), np.ones_like(scores, dtype=bool),
            np.arange(n).reshape(-1, 3), np.repeat(np.arange(n // 3), 3))


class LocalizationMetrics(unittest.TestCase):
    def test_forced_selection_ties_slot_boundaries_and_missing(self):
        z, w, valid, groups, scenes = fixture()
        w[0, [0, 1560]] = True
        w[1, 11] = w[2, 12] = w[4, -1] = True
        valid[3:, 0] = False
        z[4, -1] = 1.
        r = summarize(z, w, valid, groups, scenes, probabilities=False)
        self.assertEqual((r['n'], r['no_w'], r['w']), (6, 2, 5))
        self.assertEqual((r['top1'], r['hit144'], r['w144']), (2, 3, 4))
        self.assertEqual((r['missing'], r['missing1'], r['missing144']), (3, 2, 3))
        self.assertEqual(r['leave_top1'], [1/3, 1/3])
        np.testing.assert_allclose(r['leave_hit144'], [1/3, 2/3])
        a = r['same_address']
        self.assertEqual((a['wins'], a['ties'], a['losses']), (1, 4, 0))
        self.assertNotIn('brier', r)
        self.assertNotIn('high90', r)
        json.dumps(r, allow_nan=False)

    def test_two_donor_directions_keep_recipient_labels(self):
        z, w, valid, groups, scenes = fixture(3)
        groups[0] = [0, 2, 1]
        w[[0, 1, 2], [100, 200, 300]] = True
        z[[0, 1, 2], [200, 300, 100]] = 4.
        z[0, 100] = 1.
        r = summarize(z, w, valid, groups, scenes)
        self.assertEqual((r['top1'], r['hit144']), (0, 1))
        self.assertEqual((r['peer1']['top1'], r['peer1']['w144']), (3, 3))
        self.assertEqual((r['peer2']['top1'], r['peer2']['w144']), (0, 0))
        a = r['same_address']
        self.assertEqual((a['losses'], a['peer1']['losses']), (3, 3))
        self.assertEqual((a['peer2']['wins'], a['peer2']['ties']), (1, 2))
        self.assertIsNone(r['leave_top1'])
        self.assertIsNone(r['leave_hit144'])
        rev = summarize(z, w, valid, groups[:, ::-1], scenes)
        self.assertEqual(rev['peer1'], r['peer2'])
        self.assertEqual(rev['peer2'], r['peer1'])

    def test_scene_weight_not_history_weight(self):
        z, w, valid, groups, scenes = fixture(9)
        scenes[:6] = 9
        for i in range(6):
            z[i, i] = 1.
            w[i, i] = True
        r = summarize(z, w, valid, groups, scenes)
        self.assertEqual((r['top1'], r['hit144']), (6, 6))
        for key in ('top1', 'hit144'):
            self.assertEqual(r['scene_'+key], .5)
            self.assertEqual(r['leave_'+key], [0., 1.])

    def test_high_confidence_counts_and_brier_include_failures(self):
        z, w, valid, groups, scenes = fixture()
        z[0, 1] = np.log(9.)
        z[1, 2] = np.nextafter(np.log(9.), -np.inf)
        z[2, 3] = z[3, 0] = 1000.
        z[4] = -1000.
        valid[3:, 0] = False
        w[0, 1] = w[3, 1] = True
        r = summarize(z, w, valid, groups, scenes)
        self.assertEqual(r['high90'], dict(n=3, correct=1, coverage=.5, precision=1/3,
                                          no_w=1, missing=1))
        self.assertAlmostEqual(r['brier'], (.01 + .81 + 1 + 1 + 0 + .25) / 6)
        json.dumps(r, allow_nan=False)

    def test_undefined_rates(self):
        for n in (0, 3):
            r = summarize(*fixture(n))
            self.assertIsNone(r['high90']['precision'])
            self.assertIsNone(r['same_address']['win_rate'])
            self.assertEqual(r['high90']['coverage'], 0. if n else None)
            self.assertEqual(r['brier'], .25 if n else None)
            json.dumps(r, allow_nan=False)

    def test_malformed_data_rejected(self):
        z, w, valid, groups, scenes = fixture(3)
        with self.assertRaises(ValueError):
            summarize(z.astype(np.float32), w, valid, groups, scenes)
        with self.assertRaises(ValueError):
            summarize(z, w, valid, [[0, 2, 2]], scenes)
        with self.assertRaises(ValueError):
            summarize(z, w, valid, groups, [0, 0, 1])
        valid[0, 1] = False
        with self.assertRaises(ValueError):
            summarize(z, w, valid, groups, scenes)
        valid[:, 1] = False
        w[0, 1] = True
        with self.assertRaises(ValueError):
            summarize(z, w, valid, groups, scenes)
        valid[:, 1] = w[1, 1] = True
        with self.assertRaises(ValueError):
            summarize(z, w, valid, groups, scenes)
        w[1, 1] = False
        z[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            summarize(z, w, valid, groups, scenes)
