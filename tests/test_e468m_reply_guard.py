"""Synthetic candidate-level tests for M29c. No experimental inputs."""
import unittest

import numpy as np

from experiments.E4_68M_relations import reply_guard as rg


class ReplyGuard(unittest.TestCase):
    def test_same_interval_and_other_interval_are_distinct(self):
        base = np.array([[1, 1, 1, 0]], bool)
        eligible = np.ones_like(base)
        alarm = np.broadcast_to(base, (3, 2, *base.shape)).copy()
        alarm[0, 0, 0] = False
        alarm[2, 0, 0, :2] = False
        support = np.zeros((*alarm.shape, 3), int)
        rows = np.zeros((2, 7), int)
        rows[:, 3] = [4, 7]
        for a, states in enumerate(([[4, 3, 0], [4, 0, 0]], [[4, 0, 0], [3, 3, 3]],
                                    [[4, 4, 4], [0, 1, 2]], [[4, 3, 4], [3, 3, 3]])):
            sites, aligned, mixed = rg.ru.reduce_segments(rows, np.array(states))
            support[0, 0, 0, a] = [len(sites), aligned, mixed]
        result = rg.guards(base, eligible, alarm, support)
        self.assertEqual(result['fine_mixed'].tolist(), [[True, False, False, False]])
        self.assertEqual(result['fine_any'].tolist(), [[True, True, False, False]])
        self.assertEqual(result['fine_coarse'].tolist(), [[False, False, True, False]])
        np.testing.assert_array_equal(result['reverse_any'], base)
        np.testing.assert_array_equal(result['coarse_mixed'], result['coarse'])
        self.assertFalse(alarm[0, 0].any())

    def test_reject_out_of_scope_changes(self):
        base = np.array([[True, False]])
        eligible = np.array([[False, True]])
        for invalid in ([False, False], [True, True]):
            alarm = np.broadcast_to(base, (3, 2, *base.shape)).copy()
            alarm[0, 0, 0] = invalid
            with self.assertRaisesRegex(ValueError, 'frozen intervention'):
                rg.guards(base, eligible, alarm, np.zeros((*alarm.shape, 3), int))

    def test_complete_denominators_and_gain_loss(self):
        ids = np.array(sorted(rg.WATCH))
        base = np.zeros((len(ids), 34), bool)
        base[1, 0] = base[2, 0] = base[3, 4] = True
        y, c = np.zeros_like(base), np.zeros_like(base)
        y[0, 0] = y[1, 0] = c[2, 0] = c[4, 0] = True
        owner = dict(ids=ids, component=np.array([3, 7, 7, 6, 1]),
                     y=y, contact=c, quiet=~base)
        data = dict(ids=ids)
        for arm in rg.ru.lev.ARMS:
            alarm = np.broadcast_to(base, (3, 2, *base.shape)).copy()
            alarm[0, 0] = False
            support = np.zeros((*alarm.shape, 3), int)
            support[0, 0, 1, 0, 2] = 1
            data.update({arm+'_base': base, arm+'_eligible': np.ones_like(base),
                         arm+'_alarm': alarm, arm+'_support': support})
        report = rg.evaluate(data, owner)
        for arm in rg.ru.lev.ARMS:
            original, expanded = report[arm]['original'], report[arm]['expanded']
            self.assertEqual(original['total'], dict(danger=2, contact=2, free=1))
            self.assertEqual(sum(expanded['total'].values()), len(ids)*33)
            plain = original['methods']['fine']
            self.assertEqual(plain['changed_components'], [[7, 1, 1, 0]])
            self.assertEqual(plain['loss_danger'], [[13, 0, 7]])
            self.assertEqual(plain['gain_contact'], [[105, 0, 7]])
            self.assertEqual(original['methods']['fine_mixed']['loss_danger'], [])
            self.assertEqual(expanded['methods']['fine']['gain_free'], [[107, 4, 6]])
            watch = report[arm]['watch']
            self.assertEqual([row['history'] for row in watch], list(rg.WATCH))
            self.assertFalse(any(watch[-1]['after'].values()))
