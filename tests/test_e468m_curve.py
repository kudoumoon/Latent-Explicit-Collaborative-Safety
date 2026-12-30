from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import curve


class TestScaleCurve(unittest.TestCase):
    def test_coverage_and_no_infold_values(self):
        # Give all in-fold rows the opposite score. L's measured sites must
        # never become grid nominations, even when a site array is present.
        with tempfile.TemporaryDirectory() as folder, patch.object(curve.score, 'SIZE', 1):
            folder = Path(folder)
            for n, expected in [(1, 3), (2, 3), (3, 1)]:
                files = {}
                for j, folds in enumerate(curve.splits(n)):
                    test = np.flatnonzero(~np.isin(curve.FOLD, folds))
                    risk = np.ones((39, 34), np.float32)
                    risk[test] = 0
                    site = np.zeros((39, 34, 5), np.float32)
                    site[..., 0] = 1
                    site[test, :, 4] = 2
                    if n == 1:
                        data = dict(test=test, risk=risk[test], site=site[test])
                    else:
                        data = dict(risk=risk, site=site, vote=0, pair=0)
                        if n == 2:
                            data.update(pooled=0, site=site[..., :4])
                    for seed in curve.SEEDS:
                        name = f'{curve.PREFIX[n]}_{j}_{seed}.npz'
                        np.savez(folder/name, **data)
                        files[name] = curve.digest(folder/name)
                rows = curve.collect(folder, files, n)
                self.assertEqual(rows['risk'].shape, (39, expected, 4, 34))
                self.assertFalse(rows['risk'].any())
                for h, ids in enumerate(rows['subset']):
                    self.assertEqual(len(set(ids)), expected)
                    for j in ids:
                        self.assertNotIn(h//3 % 4, curve.splits(n)[j])
                if n == 2:
                    self.assertNotIn('picks', rows)
                    self.assertEqual(curve.splits(n)[0], (2, 3))
                else:
                    self.assertTrue((rows['picks'][..., 0] == 4).all())

    def test_seed_mean_precedes_rank_and_alarm(self):
        # Shared runner-up outranks individual winners on mean scores.
        pred = []
        for i, p in enumerate([0., .5, 1.]):
            site = np.zeros((1, 1, 5), np.float32)
            site[..., i], site[..., 4] = 3, 2
            pred.append((np.array([[p]]), site))
        result = curve.nominate(pred)
        np.testing.assert_array_equal(result['picks'][0, :, 0, 0], [0, 1, 2, 4])
        np.testing.assert_array_equal(result['risk'][0, :, 0], [0., .5, 1., .5])
        np.testing.assert_array_equal(result['picks'][0, -1, 0], [4, 0, 1, 2])
        with self.assertRaisesRegex(ValueError, 'seed coverage'):
            curve.nominate(pred[:2])

    def test_per_case_loss_and_active_only(self):
        # One active proxy, one fixed proxy and one active label outside taps.
        truth = dict(y=np.array([[True, True, True, False, False]]),
                     contact=np.array([[False, False, False, True, False]]),
                     kind=np.array([[1, 2, 1, 0, 0]]), proxy=np.zeros((1, 5, 1, 5), bool))
        truth['proxy'][0, :2, 0, 3] = True
        risk = np.broadcast_to(np.array([0., .5, 1.])[None, :, None, None], (1, 3, 4, 5))
        data = dict(risk=risk, picks=np.broadcast_to(np.arange(4), (*risk.shape, 4)))
        row = curve.evaluate(data, truth)['mean']
        self.assertAlmostEqual(row['brier'], 1.25/3)
        self.assertEqual(row['missed'], 1.)
        self.assertAlmostEqual(row['false_free'], 2/3)
        self.assertAlmostEqual(row['false_contact'], 2/3)
        self.assertEqual(row['hit4'], 1.)
        self.assertAlmostEqual(row['joint4'], 2/3)
        self.assertNotIn('hit4', curve.evaluate(dict(risk=risk), truth)['mean'])

    def test_reject_substituted_keys_rows_hash_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'pred.npz'
            test = np.array([0, 1])
            base = dict(test=test, risk=np.zeros((2, 34)), site=np.zeros((2, 34, 7800)))
            for reason, change in [('keys', dict(extra=1)), ('test order', dict(test=test[::-1])),
                                   ('risk values', dict(risk=np.full((2, 34), np.nan))),
                                   ('site scores', dict(site=np.full((2, 34, 7800), np.inf)))]:
                np.savez(path, **{**base, **change})
                with self.assertRaisesRegex(ValueError, reason):
                    curve.read(path, curve.digest(path), 1, test)
            with self.assertRaisesRegex(ValueError, 'prediction hash'):
                curve.read(path, '0'*64, 1, test)
