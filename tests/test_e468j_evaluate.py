import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68J_evidence import evaluate as e


class TestJScoring(unittest.TestCase):
    def test_sphere_only_eligible_center(self):
        z = np.array([[1., 0., .5, 1.], [1., 1., .6, 1.], [1., 1., .5, 1.]])
        rays = np.array([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 1., .2]])
        act = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        np.testing.assert_array_equal(e.protection(z, rays, act), [True, False, False])

    def test_guard_requires_old_alarm_and_cannot_change_score(self):
        prior = np.array([.6, .4, .6, .4])
        changes = dict(center=np.zeros(4), paid=np.array([-1., -1., -1., 1.]))
        arms = e.policies(prior, changes, np.array([True, True, False, False]))
        np.testing.assert_array_equal(arms['center'][0], prior)
        p, alarm = arms['paid']
        np.testing.assert_array_equal(alarm, [True, False, False, True])
        np.testing.assert_array_equal(p >= .5, [False, False, False, True])
        np.testing.assert_array_equal(e.update(np.array([0., 1.]), np.array([5., -5.])), [0., 1.])

    def test_fold_and_center_fit_are_distinct(self):
        x = np.ones((39, 2, 8))
        fits = [dict(name=name, fold=i, coefficients=[i+1]*8 if name == 'free' else [1]*8+[2]*8,
                     train=[g for g in range(13) if g % 4 != i],
                     test=[g for g in range(13) if g % 4 == i])
                for name in ('full', 'free') for i in range(4)]
        feats = dict(center=x, measured=x*3)
        rows = e.motion(feats, fits)
        np.testing.assert_array_equal(rows['paid'], np.full((39, 2), 56.))
        np.testing.assert_array_equal(rows['center'][:, 0], 8*(np.arange(39)//3 % 4+1))
        fits[1]['test'] = fits[0]['test']
        with self.assertRaisesRegex(ValueError, 'split'):
            e.motion(feats, fits)

    def test_parent_counts_keep_offsetting_changes(self):
        y = np.zeros((6, 3), bool)
        y[:, 0] = True
        contact = np.zeros_like(y)
        contact[:, 1] = True
        pred, ref = np.zeros_like(y), np.zeros_like(y)
        pred[0, :] = True
        ref[3, :] = True
        change = e.transitions(pred, ref, y, contact)
        self.assertEqual(change['missed']['parents'], [-1, 1])
        self.assertEqual(change['false_free']['parents'], [1, -1])
        self.assertEqual(change['false_contact']['net'], 0)
        for key in ('added_free', 'cleared_free', 'added_contact', 'cleared_contact', 'lost', 'recovered'):
            self.assertEqual(change[key], 1)

    def test_no_inter_parent_comparisons(self):
        p = np.tile([.8, .9, .7, .1, .3, .2], 7)[:39, None]
        y = np.tile([False, True, False, False, False, True], 7)[:39, None]
        rank = 2*y.astype(int)
        r = e.original(p, p >= .5, y, np.zeros_like(y), rank)
        self.assertEqual([r['swap'][k] for k in ('n', 'win', 'loss')], [26, 20, 6])
        self.assertEqual([r[k] for k in ('missed', 'false_free', 'hit4', 'joint4')], [6, 14, 13, 7])

    def test_ensemble_checks_site_before_ranking(self):
        p = np.full((1, 1), .5)
        site = np.array([[[.1, .7, .3, .8, .9]]])
        files = dict.fromkeys(['m.npz', *(f'm_{seed}.npz' for seed in e.SEEDS)], 'test')
        changes = dict(center=np.zeros_like(p), paid=np.zeros_like(p))
        with patch.object(e, 'read', return_value=(p, site.astype('f'))):
            result = e.forecasts(e.Path('.'), files, 'm', changes, p > .5)
        np.testing.assert_array_equal(result['mean'][0], [[[4, 3, 1, 2]]])
        with patch.object(e, 'read', side_effect=[(p, site)]*3+[(p, -site)]):
            with self.assertRaisesRegex(ValueError, 'ensemble'):
                e.forecasts(e.Path('.'), files, 'm', changes, p > .5)


if __name__ == '__main__':
    unittest.main()
