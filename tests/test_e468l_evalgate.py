import unittest

import numpy as np

from experiments.E4_68L_evidence.evalgate import (
    PARENT, SHAPE, assemble, decide, directions, feedback, policies, selection, sensitivity,
)


class GateEvaluation(unittest.TestCase):
    def test_routed_ensemble_is_independent(self):
        seeds = np.full((3, *SHAPE), .2)
        ensemble = np.full(SHAPE, .7)
        p = assemble(seeds, ensemble)
        np.testing.assert_array_equal(p[:3], seeds)
        np.testing.assert_array_equal(p[-1], ensemble)
        with self.assertRaises(ValueError):
            assemble(seeds, np.full(SHAPE, np.nan))
        with self.assertRaises(ValueError):
            assemble(seeds[:2], ensemble)

    def test_isolated_does_not_authorize_a_change_by_itself(self):
        ref = np.array([.8, .8, .8, .3, .3, .7])
        floor = np.array([False, False, False, False, True, False])
        scope = np.array([True, True, True, True, False, False])
        p = np.array([.2, .2, .5, .5, .1, .1])
        isolated = np.array([True, False, True, False, True, True])
        expected = dict(signed=[0, 0, 1, 1, 1, 1], positive=[1]*6, isolated=[0, 1, 1, 1, 1, 1])
        for rule, alarms in expected.items():
            score, warning = decide(ref, floor, scope, p, isolated, rule)
            np.testing.assert_array_equal(warning, alarms)
            np.testing.assert_array_equal(score[~scope], ref[~scope])
        with self.assertRaises(ValueError):
            decide(ref, floor, scope | floor, p, isolated, 'signed')

    def test_control_snapshot_and_seed_specific_scopes(self):
        ref = np.full((4, *SHAPE), .3)
        ref[0, 0, 0] = .8
        other = np.full_like(ref, .6)
        floor = np.zeros_like(ref, bool)
        floor[-1, 0, 0] = True
        scope = ~floor & (ref < .5)
        old = dict(I8_risk=ref, partner=other, scope=scope, floor=floor,
                   I8_alarm=floor | (ref >= .5))
        for key, x in dict(either=other, both=ref, average=(ref+other)/2,
                           scores=ref, source=ref).items():
            for r in ('positive', 'signed'):
                risk = np.where(scope, x, ref)
                old[key+'_'+r+'_risk'] = risk
                old[key+'_'+r+'_alarm'] = floor | (risk >= .5)
        data = {k: np.zeros(SHAPE, bool) for k in ('drop', 'hit', 'unknown', 'isolated')}
        data.update(learned=ref[:3], learned_mean=other[-1])
        result, _ = policies(old, data, ['learned'])
        p, alarm = result['learned_signed']
        self.assertEqual(p[0, 0, 0], .8)
        self.assertEqual(p[-1, 0, 0], .3)
        self.assertTrue(alarm[-1].all())
        self.assertFalse(alarm[1].any())
        old['either_positive_alarm'][0, 0, 1] = False
        with self.assertRaises(ValueError):
            policies(old, data, ['learned'])

    def test_matched_expectation_and_ties(self):
        m = np.ones(6, bool)
        y = np.array([True, False, True, False, False, False])
        chosen = np.array([True, False, True, False, True, True])
        p = np.array([.5, .5, .9, .2, .7, .7])
        groups = np.array([0, 0, 1, 1, 1, 2])
        stats = selection(m, y, chosen, p, groups)
        self.assertEqual(stats['good_edits'], 2)
        self.assertAlmostEqual(stats['expected'], 1/2 + 2/3)
        self.assertEqual(stats['mixed'], 2)
        self.assertEqual(stats['selectable'], 2)
        self.assertEqual(stats['ties'], 1)
        self.assertEqual(stats['macro_auc'], .75)
        self.assertIsNone(selection(~m, y, chosen, p, groups)['macro_auc'])

    def test_reversal_and_support_counts(self):
        ref = np.zeros(SHAPE, bool)
        ref[0, :2] = True
        scope = ref.copy()
        scope[0, 2:4] = True
        y = np.zeros_like(ref)
        y[0, 1:3] = True
        p = np.where(y, .8, .2)
        result = directions(scope, ref, y, p, y, ref, 'signed')
        for key in ('add', 'remove'):
            self.assertEqual(result[key]['parent']['macro_auc'], 1.)
        z = np.zeros_like(ref)
        bits = dict(isolated=z, drop=ref, unknown=z, hit=ref)
        counts = feedback(scope, ref, bits, y, z)
        self.assertEqual(counts['remove']['remaining']['mixed_parents'], 1)
        self.assertEqual(counts['remove']['isolated']['n'], 0)
        masked = directions(scope, ref, ref | y, p, y, z, 'isolated')
        self.assertIsNone(masked['remove']['parent']['macro_auc'])
        self.assertEqual(masked['remove']['full_parent']['rows'], 2)

    def test_omission_is_paired_and_preserves_contact(self):
        y, ref, alarm, contact = np.zeros((4, *SHAPE), bool)
        ref[0, 0] = y[0, 0] = True
        contact[12, 1] = alarm[12, 1] = True
        alarm[15, 2] = y[15, 2] = True
        result = sensitivity(alarm, ref, y, contact)
        self.assertEqual(result['parent']['added_contact'][4], 1)
        self.assertEqual(sum(result['parent']['added_free']), 0)
        self.assertEqual(result['omit_parent']['lost'][0], 0)
        self.assertEqual(result['omit_fold']['added_contact'][0], 0)
        self.assertEqual(result['omit_fold']['recovered'][0], 1)
        self.assertEqual(result['omit_fold']['recovered'][1], 0)
        self.assertEqual(result['parent']['danger'][PARENT[15, 2]], 1)
