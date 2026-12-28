import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C25_response import pairs


class PairTest(unittest.TestCase):
    def test_signed_contrast_and_four_corner_targets(self):
        scores = np.array([[2., -1., -4., -1.], [0., -1., -.2, -.4], [1., -2., 2., 2.]])
        hit = np.zeros_like(scores, bool)
        hit[:, 0] = [True, False, True]
        out = pairs.flags('main', scores, hit)
        np.testing.assert_array_equal(out['ordered'], [False, True, True])
        np.testing.assert_array_equal(out['strict'], [False, True, False])
        np.testing.assert_array_equal(out['absolute'], [True, True, False])
        np.testing.assert_array_equal(out['joint'], [False, False, True])
        self.assertNotIn('joint', pairs.flags('main', scores))
        # Both within-history orders can be right even when one across-history order fails.
        rev = np.array([[1., 2., 0., 3.], [1., -1., -2., 2.]])
        out = pairs.flags('reverse', rev, np.array([[1, 0, 0, 1], [1, 0, 0, 0]], bool))
        np.testing.assert_array_equal(out['joint'], [True, False])
        np.testing.assert_array_equal(out['strict'], [False, True])
        np.testing.assert_array_equal(out['strict_joint'], [False, False])

    def test_pair_order_ties_and_no_alarm_location(self):
        scores = np.array([[0., -1.e-9], [-.1, -1.], [0., -1.]])
        hits = np.array([[1, 0], [1, 0], [0, 0]], bool)
        for panel in ('within', 'across'):
            out = pairs.flags(panel, scores, hits)
            np.testing.assert_array_equal(out['ordered'], [False, True, True])
            np.testing.assert_array_equal(out['absolute'], [True, False, True])
            np.testing.assert_array_equal(out['joint'], [False, True, False])

    def test_stable_outcomes_dedup_and_exclusions(self):
        ix = np.arange(102).reshape(1, 3, 34)
        y = np.zeros_like(ix)
        y[:, :, 3] = 1
        y[0, 2, 2] = 2
        gate = np.ones_like(y, bool)
        gate[0, 2, 3] = False
        main = np.array([[4, 38, 2, 36], [39, 5, 36, 2]])
        stable = pairs.stable_rows(ix, y, gate, main)
        np.testing.assert_array_equal(stable['matched_free'], [[2, 36]])
        np.testing.assert_array_equal(stable['all_block'], [[3, 37]])
        self.assertTrue((stable['all_free'] % 34 >= 2).all())
        self.assertFalse(np.isin(stable['all_free'], [70, 71]).any())
        s = pairs.stability(np.array([[.1, .2], [.1, -.2], [-.1, -.1]]), False)
        np.testing.assert_array_equal(s['alarm_flip'], [False, True, False])
        np.testing.assert_array_equal(s['both_wrong'], [True, False, False])
        np.testing.assert_array_equal(s['both_correct'], [False, False, True])

    def test_scene_equal_macro_and_paired_direction(self):
        events = dict(early=dict(joint=np.array([1, 1, 1, 0], bool)),
                      C24=dict(joint=np.array([1, 0, 0, 1], bool)))
        result = pairs.summary(events, np.array([0, 0, 1, 3]), np.array([0, 1]))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['methods']['early']['macro']['joint'], .5)
        change = result['methods']['C24']['early_minus']['joint']
        self.assertEqual((change['gain'], change['loss']), (2, 1))
        self.assertEqual(change['macro'], -.125)
        self.assertEqual(change['leave'], [-1., .75])

    def test_conditional_brier_excludes_first_hits_and_nonbinary(self):
        raw = dict(label=np.array([['BLOCK', 'BLOCK', 'FREE', 'CONTACT', 'STOP']]),
                   first__early=np.array([[1, 0, 0, 0, 0]], bool),
                   hit__early=np.array([[1, 1, 0, 0, 0]], bool),
                   risk__early=np.zeros((1, 5)), after__early=np.full((1, 5), -1.))
        result = pairs.after_miss(raw)
        self.assertEqual(result['binary']['n'], 2)
        self.assertEqual(result['danger']['later_hits'], 1)
        self.assertEqual(result['binary']['first_hits'], 1)
        self.assertEqual(result['binary']['dropped'], 2)
        self.assertGreater(result['danger']['brier_after'], .25)
        self.assertLess(result['free']['brier_after'], .25)

    def test_fixed_queue_uses_only_moving_unknown_and_scores(self):
        actions = np.ones((2, 7, 3))
        actions[:, 6] = 0.
        raw = dict(actions=actions, v3=np.full((2, 7), 'UNKNOWN'))
        raw['v3'][0, 0] = 'REJECT'
        raw['v3'][1, :4] = 'PASS'
        selected = np.array([[0, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 0]], bool)
        for k in pairs.RISKS:
            raw['risk__'+k] = np.full((2, 7), -1.)
        raw['queue__C24'] = selected
        pairs.queue(raw)
        np.testing.assert_array_equal(raw['queue__early'], selected)
        raw['queue__C24'] = ~selected
        with self.assertRaises(ValueError):
            pairs.queue(raw)

    @staticmethod
    def predictions():
        raw = dict(actions=np.zeros((90, 34, 3)), ids=np.tile(np.arange(144), (90, 1)),
                   after__early=np.zeros((90, 34)))
        for k in pairs.MODES:
            raw['risk__'+k] = np.zeros((90, 34))
            raw['idx__'+k] = np.broadcast_to(np.arange(4), (90, 34, 4))
        return raw

    def test_validation_and_receipt_reject_tampering(self):
        raw = self.predictions()
        pairs.validate(raw, raw)
        for key, value in [('ids', raw['ids'][:, ::-1]), ('idx__roll', raw['idx__early']-1),
                           ('after__early', np.full((90, 34), np.nan)),
                           ('after__early', np.ones((90, 34))),
                           ('idx__geo', raw['idx__geo']*0), ('risk__late', np.zeros(90)),
                           ('idx__static', raw['idx__static'][..., ::-1])]:
            with self.assertRaises(ValueError):
                pairs.validate({**raw, key: value}, raw)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'exit').write_text('0')
            pin = pairs.dump(folder/'done.json', dict(predictions='unmatched'))
            np.savez(folder/'predictions.npz', **raw)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                pairs.load(folder, folder, pin)

    def test_sealed_archives_to_paired_gain_case(self):
        x = self.predictions()
        x['actions'][:, 0, 0] = 1.
        x['actions'][:, 1, 2] = 1.
        x['risk__early'][0, :2] = [-1., -2.]
        x['risk__static'] = x['risk__early']
        x['after__early'] = x['risk__early']-1.
        old = dict(actions=x['actions'], ids=x['ids'], risk__H=x['risk__late'],
                   idx__H=x['idx__early'])
        proof = np.zeros((90, 34, 144), bool)
        proof[0, 0, 1] = True
        raw = dict(old, proof=proof, label=np.full((90, 34), 'BLOCK'), group=np.zeros(90, int),
                   scene=np.zeros(90, int), v3=np.full((90, 34), 'UNKNOWN'),
                   prior__risk__G=x['risk__late'], query__dual_geo=proof.any(-1),
                   queue__H=x['actions'].any(-1), hit__H=proof.any(-1),
                   data__ix=np.arange(3060).reshape(30, 3, 34), data__gate=True, data__y=1,
                   data__scene=np.zeros(30, int))
        raw['label'][0, 1] = 'FREE'
        raw.update({'row__'+key: np.array([[0, 1]]) for key in pairs.PANELS})
        with tempfile.TemporaryDirectory() as directory:
            prev, folder = Path(directory)/'previous', Path(directory)/'new'
            for f in (prev, folder):
                f.mkdir()
                (f/'exit').write_text('0')
            summary = pairs.dump(prev/'summary.json',
                                 dict(artifacts=dict(private=pairs.natural.save(prev, 'private', raw))))
            old_pin = pairs.dump(prev/'done.json', dict(summary=summary,
                                 predictions=pairs.natural.save(prev, 'predictions', old)))
            pin = pairs.dump(folder/'done.json',
                             dict(predictions=pairs.natural.save(folder, 'predictions', x)))
            with patch.object(pairs, 'C24', old_pin):
                result, _ = pairs.load(prev, folder, pin)
        pairs.queue(result)
        for k in pairs.MODES:
            result['hit__'+k] = proof.any(-1)
        cases = {}
        report = pairs.contrasts(result, 'within', result['row__within'], np.array([0]), cases)
        json.dumps([report, cases], allow_nan=False)
        self.assertEqual(report['methods']['C24']['early_minus']['joint']['gain'], 1)
        action = cases['within_joint_gain'][0]['methods']['early']
        self.assertTrue(action['places'][1]['offline_hit'])
        self.assertTrue(action['queued'])
        self.assertFalse(action['alarm'])
        self.assertIsNone(cases['within_joint_loss'])
