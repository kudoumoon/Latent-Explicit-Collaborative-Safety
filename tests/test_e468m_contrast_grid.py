import json
import unittest

import numpy as np
import torch

from experiments.E4_68M_relations.contrast_grid import loss, prepare, stats


def fixture(events=1):
    bank = np.zeros((34, 3))
    bank[2::2, 0] = np.arange(1, 17)
    bank[3::2, 1] = np.arange(1, 17)
    return np.zeros((3*events, 34, 2)), np.repeat(bank[None], 3*events, axis=0)


class ContrastGridTest(unittest.TestCase):
    def test_opposite_endpoints_and_event_specific_dispatch(self):
        bounds, action = fixture(2)
        bounds[:2, 2] = [[1, 2], [3, 5]]
        bounds[:2, 3] = [[-1, 1], [7, 8]]
        action[3:, 2:] = np.roll(action[3:, 2:], 1, axis=1)
        target = prepare(bounds, action, 'cpu')
        self.assertEqual(target.pairs[0, 0].tolist(), [2, 3])
        self.assertEqual(target.pairs[1, 0].tolist(), [2, 33])
        self.assertEqual(target.delta[0, :, 2].tolist(), [[-4, -1], [1, 2], [3, 5]])
        self.assertEqual(target.double[0, 0, 0].tolist(), [2, 8])
        mid = torch.tensor(bounds.mean(-1), dtype=torch.float32)
        torch.testing.assert_close(loss(mid, target), torch.zeros(3))
        for row in stats(mid.numpy(), bounds, action).values():
            self.assertEqual(row['covered'], row['n'])

    def test_huber_scale_gradients_and_event_weight(self):
        bounds, action = fixture(2)
        for gap, term in ((.4, 1.5), (.1, .125)):
            x = torch.zeros(6, 34)
            x[0, 2] = gap
            actual = loss(x.requires_grad_(), prepare(bounds, action))
            expected = term*torch.tensor([1/102, 2/102, 2/48])/2
            torch.testing.assert_close(actual, expected)
            actual.sum().backward()
            self.assertGreater(float(x.grad[0, 2]), 0.)
            self.assertEqual(float(x.grad[3:].abs().sum()), 0.)

    def test_stats_count_all_predictions_and_strict_signs(self):
        bounds, action = fixture()
        bounds[0, 2] = .4
        x = np.zeros((3, 34))
        report = stats(x, bounds, action)
        json.dumps(report, allow_nan=False)
        for name, n, identifiable in (('gap', 102, 1), ('delta', 102, 2), ('double', 48, 2)):
            row = report[name]
            self.assertEqual((row['n'], row['pred_zero']), (n, n))
            self.assertEqual((row['sign_n'], row['ties']), (identifiable, identifiable))
            self.assertEqual(row['covered'], n-identifiable)
            self.assertAlmostEqual(row['mae_m'], .4*identifiable/n)
            self.assertEqual(row['mae_m'], row['zero_mae_m'])
        bounds[0, 3] = [-.3, -.1]
        bounds[0, 4] = [0., .2]
        x[0, 2:5] = [.4, .3, -.1]
        row = stats(x, bounds, action)['gap']
        self.assertEqual((row['correct'], row['wrong'], row['ambiguous']), (1, 1, 100))
        self.assertAlmostEqual(row['mae_m'], .5/102)

    def test_double_rejects_additive_history_and_action_offsets(self):
        bounds, action = fixture()
        x = torch.arange(3.)[:, None] + torch.arange(34.)
        cost = loss(x, prepare(bounds, action))
        self.assertGreater(float(cost[1]), 0.)
        self.assertEqual(float(cost[2]), 0.)
        self.assertEqual(stats(x.numpy(), bounds, action)['double']['pred_zero'], 48)

    def test_invalid_inputs_are_not_silently_dropped(self):
        bounds, action = fixture()
        with self.assertRaises(ValueError):
            prepare(bounds[:2], action[:2])
        with self.assertRaises(ValueError):
            prepare(bounds, action*0)
        with self.assertRaises(ValueError):
            prepare(bounds.astype(np.float32), action)
        bad = action.copy()
        bad[1, [2, 3]] = bad[1, [3, 2]]
        with self.assertRaises(ValueError):
            prepare(bounds, bad)
        with self.assertRaises(ValueError):
            loss(torch.full((3, 34), torch.nan), prepare(bounds, action))
        with self.assertRaises(ValueError):
            stats(np.zeros((3, 33)), bounds, action)
        for invalid in ([1., 0.], [0., np.inf], [np.nan, 1.]):
            bounds[0, 0] = invalid
            with self.assertRaises(ValueError):
                prepare(bounds, action)
