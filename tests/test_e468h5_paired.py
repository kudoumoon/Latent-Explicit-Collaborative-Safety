from itertools import product
import unittest

from experiments.E4_68H5_update.paired import score


class Paired(unittest.TestCase):
    def setUp(self):
        # Synthetic cases exercise accounting only. Local history IDs repeat by group.
        keys = [dict(group=i//3, history=0, action=i%3) for i in range(6)]
        labels = ['BLOCK', 'FREE', 'CONTACT', 'PENETRATION', 'FREE', 'CONTACT']
        self.refs = [dict(k, status=v) for k, v in zip(keys, labels)]
        before = ['PASS', 'PASS', 'REJECT', 'PASS', 'UNKNOWN', 'UNKNOWN']
        after = ['REJECT', 'REJECT', 'UNKNOWN', 'UNKNOWN', 'PASS', 'REJECT']
        self.a = [dict(k, cost=4, decision=v) for k, v in zip(keys, before)]
        self.b = [dict(k, cost=4, decision=v) for k, v in zip(keys, after)]
        self.options = dict(stage='decision', budget=4, unit='patch')

    def test_pairing_and_unknown(self):
        report = score(self.refs, self.a, reversed(self.b), **self.options)
        self.assertIsNone(report['execution'])
        self.assertIsNone(report['alert'])
        overall = report['decision']['overall']
        self.assertEqual((overall['fixed'], overall['introduced']), (1, 1))
        self.assertEqual((overall['scored'], overall['legal']), (6, 4))
        self.assertEqual(overall['baseline']['unsafe_passes'], 2)
        self.assertEqual(overall['candidate'], dict(cost=8, unsafe_passes=0, free_rejects=1,
                         contact_rejects=1, legal_passes=1, unknown=2, decided=4))
        contact = overall['by_truth']['CONTACT']
        self.assertEqual((contact['fixed'], contact['introduced']), (0, 0))
        self.assertEqual((contact['error_to_unknown'], contact['unknown_to_error']), (1, 1))
        self.assertEqual(overall['by_truth']['PENETRATION']['error_to_unknown'], 1)
        groups = report['decision']['groups']
        self.assertEqual([(g['group'], g['fixed'], g['introduced']) for g in groups],
                         [(0, 1, 1), (1, 0, 0)])
        self.assertEqual(sum(g['candidate']['cost'] for g in groups), 8)

    def test_alerts_do_not_issue_decisions(self):
        keys = [dict(group=r['group'], history=r['history'], action=r['action'], cost=0)
                for r in self.refs]
        quiet = [dict(k, alert=False) for k in keys]
        loud = [dict(k, alert=True) for k in keys]
        report = score(self.refs, quiet, loud, stage='alert', budget=0, unit='patch')
        self.assertIsNone(report['decision'])
        self.assertIsNone(report['execution'])
        overall = report['alert']['overall']
        self.assertEqual((overall['fixed'], overall['introduced']), (2, 4))
        self.assertEqual(overall['baseline']['missed_alerts'], 2)
        self.assertEqual(overall['candidate']['contact_false_alerts'], 2)
        self.assertNotIn('unsafe_passes', overall['candidate'])
        loud[0]['alert'] = 1
        with self.assertRaises(ValueError):
            score(self.refs, quiet, loud, stage='alert', budget=0, unit='patch')

    def test_navigation_is_not_physical_danger(self):
        self.refs[0]['static_safe'] = False
        overall = score(self.refs, self.a, self.b, **self.options)['decision']['overall']
        self.assertEqual((overall['requested'], overall['navigation'], overall['scored']), (6, 1, 5))
        self.assertEqual((overall['fixed'], overall['by_truth']['PENETRATION']['n']), (0, 1))
        self.assertEqual(overall['candidate']['cost'], 8)
        self.refs[1]['static_safe'] = False
        with self.assertRaises(ValueError):
            score(self.refs, self.a, self.b, **self.options)

    def test_budget_and_reuse(self):
        self.b[0]['cost'] = 3
        with self.assertRaises(ValueError):
            score(self.refs, self.a, self.b, **self.options)
        report = score(self.refs, self.a, self.b, scope='action', **self.options)
        self.assertEqual(report['decision']['overall']['candidate']['cost'], 23)
        with self.assertRaises(ValueError):
            score(self.refs, self.a, self.b, scope='action', exact=True, **self.options)
        for cost in (5, -1, True, 4.0):
            self.b[0]['cost'] = cost
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                score(self.refs, self.a, self.b, scope='action', **self.options)

    def test_census_and_channel_contracts(self):
        for refs, a, b in (([], [], []), (self.refs, self.a[:-1], self.b[:-1]),
                           (self.refs, self.a, self.b[:-1]),
                           (self.refs*2, self.a, self.b), (self.refs, self.a*2, self.b)):
            with self.assertRaises(ValueError):
                score(refs, a, b, **self.options)
        for change in (dict(action=17), dict(status='BLOCK'), dict(decision='ALERT'),
                       dict(alert=True), dict(executed=True), dict(action=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score(self.refs, self.a, [dict(self.b[0], **change)]+self.b[1:], **self.options)
        self.refs[0]['status'] = 'REVIEW'
        with self.assertRaises(ValueError):
            score(self.refs, self.a, self.b, **self.options)

    def test_all_reject_and_all_unknown(self):
        reject = [dict(row, decision='REJECT') for row in self.a]
        pending = [dict(row, decision='UNKNOWN') for row in self.b]
        overall = score(self.refs, reject, pending, exact=True, **self.options)['decision']['overall']
        self.assertEqual(overall['baseline']['legal_passes'], 0)
        self.assertEqual(overall['baseline']['contact_rejects'], 2)
        self.assertEqual(overall['candidate']['decided'], 0)
        self.assertEqual(overall['fixed'], 0)

    def test_every_decision_transition(self):
        states = ('PASS', 'REJECT', 'UNKNOWN')
        for truth, a, b in product(('BLOCK', 'FREE', 'CONTACT'), states, states):
            refs = [dict(self.refs[0], status=truth)]
            first, second = [dict(self.a[0], decision=a)], [dict(self.b[0], decision=b)]
            counts = score(refs, first, second, **self.options)['decision']['overall']
            t = 'PENETRATION' if truth == 'BLOCK' else truth
            table = counts['by_truth'][t]
            self.assertEqual(table['transitions'][a][b], 1)
            wrong = 'PASS' if truth == 'BLOCK' else 'REJECT'
            self.assertEqual((b == wrong)-(a == wrong),
                             counts['introduced']-counts['fixed']
                             +table['unknown_to_error']-table['error_to_unknown'])
            self.assertEqual((b == 'UNKNOWN')-(a == 'UNKNOWN'),
                             table['correct_to_unknown']+table['error_to_unknown']
                             -table['unknown_to_correct']-table['unknown_to_error'])
            for arm in ('baseline', 'candidate'):
                self.assertEqual(counts[arm]['decided']+counts[arm]['unknown'], counts['scored'])
