import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations.joint_score import cross, compare, UNITS, scores


class MatchedScore(unittest.TestCase):
    def test_calibration_law_is_pinned(self):
        x = np.array([[0., .5], [.4, 1.]])
        fixed = np.zeros_like(x)
        fold = np.array([1, 0])
        law = {j:dict(weight=np.array([[2.], [0.]]), bias=np.array([-j, 0.])) for j in (0, 1)}
        observed = .5+.5/(1+np.exp(fold[:, None]-2*x))
        np.testing.assert_allclose(cross(x,fixed,fold,observed,'old',law),observed)
        with self.assertRaisesRegex(Exception,'probability drift'):
            cross(x,fixed,fold,observed+.02,'old',law)

    def test_report_both_directions(self):
        def table(out):
            return {k:(np.arange(3),np.array(out)) for k in UNITS}
        result, _ = compare(table([1,0,0]),table([0,1,1]),np.arange(3))
        self.assertEqual(result['miss']['gain'],2)
        self.assertEqual(result['alt_both']['gain'],1)

    def test_seed_consumer_does_not_destroy_ensemble_support(self):
        def fields(folder, meta, arm, seed, probe):
            z = np.zeros((1, 1))
            return dict(fixed=z, source=z, risk=z, old_law=z,
                        support=np.full((1, 1, 2), seed-6800., float))
        common = {s:None for s in (6801, 6802, 6803)}
        pkg = 'experiments.E4_68M_relations.joint_score'
        with patch(pkg+'.pe.fields', side_effect=fields), patch(
                pkg+'.cross', side_effect=lambda x, *args:x):
            support = {}
            for key, row in scores(None, {}, 'signature', np.zeros(1), common, {}, 'joint'):
                support[key] = row.pop('support')
        self.assertEqual(set(support), {'6801','6802','6803','mean'})
        np.testing.assert_array_equal(support['mean'], np.full((1, 1, 2), 2.))
