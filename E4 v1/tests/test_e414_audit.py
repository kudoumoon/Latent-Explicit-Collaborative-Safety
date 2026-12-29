"""Decision-table fixtures only. No scene rendering or feature extraction."""
import json
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_14_material import audit as a


SEEDS = tuple(range(851, 863))


def records(joint=False):
    rows = []
    for seed, world, cid in product(SEEDS, a.WORLDS, a.PROPOSALS):
        side = 'plus' if world[0] == '1' else 'minus'
        if world[2] == '1':
            side = 'minus' if side == 'plus' else 'plus'
        truth = {'contact': 'CONTACT', 'clear': 'FREE'}.get(cid, a.PEN if cid == side else 'FREE')
        pred = dict(quiet='UNKNOWN', alarm=a.PEN)
        if joint:
            pred['joint'] = 'UNKNOWN' if world[-1] == '1' and cid in a.SIDES else truth
        rows.append(dict(seed=seed, world=world, cid=cid, truth=truth,
                         v3=dict(decision='PASS'), pred=pred))
    return rows


@patch.object(a, 'SEEDS', SEEDS)
class AuditTests(unittest.TestCase):
    def test_cpu_both_denominators_and_alarm_costs(self):
        result = a.score(records())
        self.assertEqual(result['bootstrap'], {})
        for group in ('main', 'blind'):
            quiet, alarm = (result[group][k] for k in ('quiet', 'alarm'))
            self.assertEqual((quiet['n'], quiet['unknown'], quiet['correct']), (384, 384, 0))
            self.assertEqual(quiet['old_pass']['missed'], 96)
            self.assertEqual(quiet['actionable'], 384)
            self.assertEqual(alarm['old_pass']['false_alarm'], {'FREE': 192, 'CONTACT': 96})
            self.assertEqual(alarm['old_pass']['detected'], 96)
            self.assertEqual(alarm['actionable'], 0)
            self.assertEqual(alarm['utility'], -.5)
            self.assertEqual(alarm['directions']['n'], 192)
            self.assertEqual(alarm['directions']['utility'], 0.)
            for side in a.SIDES:
                self.assertEqual(alarm['by_side'][side]['n'], 96)
                self.assertEqual(alarm['by_side'][side]['correct'], 48)

    def test_only_existing_pass_decisions_count_towards_utility(self):
        rows = records(joint=True)
        for r in rows:
            if r['cid'] in ('plus', 'clear'):
                r['v3']['decision'] = 'UNKNOWN' if r['cid'] == 'plus' else 'REJECT'
        result = a.score(rows)
        json.dumps(result, allow_nan=False)
        method = result['main']['joint']
        self.assertEqual(method['correct'], 384)
        self.assertEqual(method['old_pass']['detected'], 48)
        self.assertEqual(method['utility'], 48/384)
        self.assertEqual(method['actionable'], 144)
        self.assertEqual(method['confusion']['CONTACT']['CONTACT'], 96)
        blind = result['blind']['joint']
        self.assertEqual(blind['unknown'], 192)
        self.assertEqual(blind['old_pass']['unknown'], 96)
        self.assertEqual(blind['old_pass']['missed'], 48)

    def test_joint_minus_others_resamples_layouts_not_actions(self):
        rows = records(joint=True)
        for r in rows:
            if r['world'][-1] == '0' and r['seed'] == SEEDS[0]:
                r['pred']['joint'] = a.PEN
        result = a.score(rows[::-1])
        deltas = np.array([-.5] + [.25]*11)
        draws = np.random.default_rng(414).integers(12, size=(10000, 12))
        item = result['bootstrap']['main']['quiet']
        self.assertEqual(item['mean'], deltas.mean())
        self.assertEqual(item['negative'], 1)
        self.assertEqual(item['positive'], 11)
        np.testing.assert_allclose(item['ci95'], np.percentile(deltas[draws].mean(1), [2.5, 97.5]))
        self.assertEqual(result['bootstrap']['blind']['quiet']['ci95'], [0., 0.])

    def test_bad_panels(self):
        rows = records()
        with self.assertRaisesRegex(ValueError, 'panel size'):
            a.score(rows[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            a.score([rows[0], *rows[:-1]])
        for change in [dict(seed=0), dict(world='abcd'), dict(cid='invalid'),
                       dict(v3=dict(decision='FREE')), dict(pred=dict(alarm=a.PEN)),
                       dict(pred=dict(quiet='PASS', alarm=a.PEN))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.score([dict(rows[0], **change), *rows[1:]])
        for i in range(4):
            changed = rows.copy()
            changed[i] = dict(rows[i], truth='FREE' if rows[i]['truth'] != 'FREE' else a.PEN)
            with self.assertRaisesRegex(ValueError, 'physical label'):
                a.score(changed)
