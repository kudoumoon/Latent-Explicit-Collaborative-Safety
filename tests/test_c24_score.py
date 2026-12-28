import json
import unittest

import numpy as np

from experiments.E4_67C24_reader import score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        actions = np.zeros((2, 6, 3))
        actions[:, :5, 0] = 1.
        labels = np.array([['BLOCK', 'FREE', 'CONTACT', 'FREE', 'BLOCK', 'STOP'],
                           ['FREE', 'BLOCK', 'FREE', 'FREE', 'BLOCK', 'STOP']])
        proof = np.zeros((2, 6, 6), bool)
        proof[0, 0, 3] = proof[1, 1, 3] = proof[:, 4, 3] = True
        self.raw = dict(actions=actions, label=labels, proof=proof, scene=np.zeros(2, int),
                        v3=np.full(labels.shape, 'UNKNOWN'),
                        row__within=np.array([[0, 1], [7, 6]]),
                        row__across=np.array([[0, 6], [7, 1]]),
                        ids=np.array([[0, 3, 8, 1560, 1650, 18719]]*2))
        for mode in score.HEADS:
            raw = self.raw
            logit = np.zeros(labels.shape)
            logit[0, 0] = 1.
            logit[1, 1] = -1.
            if mode == 'C17':
                logit = -logit
            idx = np.broadcast_to([0, 1, 2, 5 if mode == 'C23' else 3], (*labels.shape, 4))
            raw['risk__'+mode] = logit
            raw['idx__'+mode] = idx
            raw['hit__'+mode] = np.take_along_axis(proof, idx, 2).any(2)
            raw['queue__'+mode] = np.broadcast_to(np.arange(6) < 4, labels.shape)

    def test_location_and_unordered_source_ids(self):
        self.assertEqual(score.location(18719), dict(id=18719, slot=11, frame=44, uv=[618, 354]))
        ids = self.raw['ids'][:1]
        result = score.indices(ids, np.array([[[1560, 8, 3, 0]]]))
        np.testing.assert_array_equal(result, [[[3, 2, 1, 0]]])
        for addresses in ([3, 0, 8, 3], [3, 0, 8, 100]):
            with self.assertRaises(ValueError):
                score.indices(ids, np.array([[addresses]]))

    def test_gain_loss_and_joint_use_same_pair(self):
        for axis in ('within', 'across'):
            result = score.changes(self.raw, axis)
            json.dumps(result, allow_nan=False)
            row = result['comparisons']['H_vs_C17']
            self.assertEqual((row['ordered']['gain'], row['ordered']['loss']), (1, 1))
            self.assertEqual(row['joint']['action_mean'], 0.)
            case = row['ordered']['gain_case'][0]
            self.assertEqual(case['heads']['H']['sources'][3]['frame'], 4)
            self.assertEqual(case['heads']['H']['review'], 'offline_hit')
            self.assertEqual(case['heads']['C23']['review'], 'offline_no_hit')
            self.assertEqual(case['v3'], 'UNKNOWN')
            other = result['comparisons']['H_vs_C23']
            self.assertIsNone(other['ordered']['gain_case'])
            self.assertEqual(other['joint']['gain'], 1)

    def test_capacity_and_no_oracle_verdict(self):
        answer = score.coverage(self.raw)
        self.assertEqual(answer['eligible'], 10)
        self.assertIsNone(answer['physical_review'])
        self.assertEqual(answer['queues']['V3_fifo']['requests'], 32)
        self.assertEqual(answer['queues']['H']['sources']['H']['hit'], 2)
        row = score.example(self.raw, [4])[0]
        self.assertTrue(row['heads']['H']['direct'])
        self.assertEqual(row['heads']['H']['review'], 'unqueued')
        matrix = score.frozen_v3(self.raw['label'], self.raw['v3'])
        self.assertEqual(matrix['counts']['CONTACT']['UNKNOWN'], 1)
        self.assertEqual(matrix['counts']['BLOCK']['PASS'], 0)
        self.assertIsNone(matrix['revised_decisions'])

    def test_invalid_budget_and_registration(self):
        self.raw['queue__H'] = np.ones((2, 6), bool)
        with self.assertRaises(ValueError):
            score.coverage(self.raw)
        self.raw['actions'][1, 0, 0] = 2.
        with self.assertRaises(ValueError):
            score.changes(self.raw, 'across')

    def test_reject_duplicate_negative_nonfinite_and_reserved(self):
        idx = np.broadcast_to(np.arange(4), (90, 34, 4))
        x = dict(ids=np.zeros((90, 144)), actions=np.zeros((90, 34, 3)),
                 idx__direct=idx, idx__H=idx, risk__H=np.zeros((90, 34)))
        score.validate(x)
        for key, value in [('idx__H', idx-1), ('idx__H', idx*0),
                           ('risk__H', np.full((90, 34), np.nan)), ('risk__C23', x['risk__H'])]:
            with self.assertRaises(ValueError):
                score.validate({**x, key: value})
