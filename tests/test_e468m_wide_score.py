"""Synthetic CPU checks for M3 train-side scoring. No capture or fitting."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import wide_score as ws


def bank(n):
    # Dispatch 0 and STOP excluded. ALT 2 and 3 alone qualify.
    return np.tile([[1., 0., 0.], [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.],
                    [0., 0., 2.]], (n, 1, 1))


class WideScore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_four_branches_and_interleaved_events(self):
        group = np.array([1, 2, 1, 2, 1, 2, 2])
        y = np.zeros((7, 5), bool)
        y[[0, 1, 6], 2] = True
        action = bank(7)
        pairs = ws.comparisons(action, y, group)
        self.assertEqual(set(map(tuple, pairs['swap'])),
                         {(0, 2, j, 2) for j in (2, 4)} |
                         {(i, 2, j, 2) for i in (1, 6) for j in (3, 5)})
        self.assertEqual(pairs['alt'].tolist(), [[0, 2, 0, 3], [1, 2, 1, 3], [6, 2, 6, 3]])
        action[6, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'event'):
            ws.comparisons(action, y, group)

    def test_order_ties_threshold_contact_and_missing_proxy(self):
        y = np.zeros((3, 5), bool)
        y[0, 2], y[:, 0] = True, True
        contact = np.zeros_like(y)
        contact[1, 2] = True
        labels = dict(y=y, contact=contact)
        pairs = ws.comparisons(bank(3), y, np.zeros(3, int))
        risk = np.zeros_like(y, dtype=float)
        risk[:, 2] = [.5, .5, .1]
        risk[0, 3] = .9
        proxy = np.zeros((3, 5, 1, 5), bool)
        proxy[0, 2, 0, 3] = proxy[1, 0, 0, 0] = True
        kind = np.zeros_like(y, dtype=int)
        kind[0, 2], kind[1, 0], kind[2, 0] = 1, 2, 1
        old = dict(proxy=proxy, kind=kind)
        values, rank = ws.measurements(labels, pairs, old, risk, np.tile(np.arange(4), (3, 5, 1)))
        stats, n, _ = ws.summarize(values, np.zeros(3, int), np.ones(3, bool))
        row = stats['micro']
        self.assertEqual([row[k] for k in ws.ERRORS], [3, 1, 1])
        self.assertEqual(row['original_miss'], 3)
        self.assertEqual([row[k] for k in ('swap_win', 'swap_tie', 'swap_both')], [1, 1, 1])
        self.assertEqual(n['swap_win']['n'], 2)
        self.assertEqual((row['alt_win'], row['alt_both'], n['alt_win']['n']), (0, 0, 1))
        self.assertAlmostEqual(row['brier'], np.mean((y-risk)**2))
        self.assertEqual(rank[0, 2], 4)
        self.assertEqual((n['moving_hit4']['n'], row['moving_joint4']), (1, 1))
        self.assertEqual((row['static_hit4'], row['static_joint4']), (1, 0))

    def test_component_rates_and_both_directions_of_change(self):
        component = np.array([1, 3, 3, 4, 4])
        panel = np.array([1, 1, 1, 1, 0], bool)
        rows = np.array([0, 1, 1, 2, 4])
        current = dict(miss=(rows, np.array([True, False, False, False, False])),
                       false_contact=(np.array([], int), np.array([], bool)),
                       brier=(np.arange(5), np.array([.5, .2, .2, .4, .7])))
        previous = dict(current, miss=(rows, np.array([False, True, True, False, True])),
                        brier=(np.arange(5), np.array([.1, .1, .5, .4, .1])))
        stats, denom, details = ws.summarize(current, component, panel)
        self.assertEqual(denom['miss'], dict(n=4, components=2))
        self.assertEqual(stats['micro']['miss'], 1)
        self.assertEqual(stats['macro']['miss'], .5)
        self.assertEqual(details['metrics']['miss']['n'], [1, 3, 0])
        self.assertIsNone(stats['macro']['false_contact'])
        self.assertEqual(denom['false_contact'], dict(n=0, components=0))
        result = ws.paired(current, previous, component, panel)
        self.assertEqual(result['miss'], dict(gain=2, loss=1))
        self.assertAlmostEqual(result['brier_delta'], .05)
        self.assertAlmostEqual(result['macro_brier_delta'], .1)
        self.assertEqual([result[k+'_components'] for k in ('better', 'worse', 'tied')], [1, 1, 1])

    def test_training_pins_roster_and_plan(self):
        plan = self.root/'plans.json'
        plan.write_text('{}')
        files = {f'{d}_{s}.npz': 'f'*64 for d in ws.DOSES for s in ws.SEEDS}
        files['plans.json'] = ws.digest(plan)
        meta = dict(arm='geometry', seeds=ws.SEEDS, dataset=ws.wide.DATA, group=ws.wide.GROUP,
                    owners=ws.wide.OWNERS, link=ws.wide.nested.LINK, steps=ws.wide.STEPS,
                    doses=ws.DOSES, target=ws.TARGET, captures=[], files=files)
        pin = self.root/'done.json'
        pin.write_text(json.dumps(meta))
        self.assertEqual(ws.manifest(self.root, 'geometry')['files'], files)
        with self.assertRaisesRegex(ValueError, 'training identity'):
            ws.manifest(self.root, 'bound')
        for key, bad in [('group', '0'*64), ('steps', 35), ('seeds', ws.SEEDS[:2])]:
            pin.write_text(json.dumps({**meta, key: bad}))
            with self.assertRaisesRegex(ValueError, 'training identity'):
                ws.manifest(self.root, 'geometry')
        pin.write_text(json.dumps(meta))
        plan.write_text('{"unapproved": []}')
        with self.assertRaisesRegex(ValueError, 'plan hash'):
            ws.manifest(self.root, 'geometry')
        with self.assertRaisesRegex(ValueError, 'plan replay'):
            ws.replay(self.root, [], [])

    @patch.object(ws, 'SHAPE', (7, 5))
    @patch.object(ws.score, 'SHAPE', (3, 5))
    @patch.object(ws.score, 'SIZE', 1)
    def test_seeds_mean_before_ranking_and_hash_failures(self):
        files = {}
        for i, seed in enumerate(ws.SEEDS):
            risk = np.full((7, 5), [0., .5, 1.][i], np.float32)
            state = np.stack([1-risk, risk, risk*0, risk*0], -1)
            site = np.zeros((3, 5, 5), np.float32)
            site[..., i], site[..., 4] = 3., 2.
            path = self.root/f'core_{seed}.npz'
            np.savez(path, risk=risk, state=state, site=site)
            files[path.name] = ws.digest(path)
        rows = list(ws.predictions(self.root, files, 'core'))
        self.assertEqual(tuple(r[0] for r in rows), ws.METHODS)
        self.assertEqual([r[3][0, 0, 0] for r in rows], [0, 1, 2, 4])
        self.assertEqual(rows[-1][1][0, 0], .5)
        np.testing.assert_allclose(rows[-1][2][0, 0], [.5, .5, 0., 0.])
        with self.assertRaisesRegex(ValueError, 'hash'):
            ws.read(path, '0'*64)
        for change, error in [(dict(risk=risk[:-1]), 'shape'), (dict(site=site*np.nan), 'nonfinite'),
                              (dict(state=1-state), 'joint'), (dict(risk=1-risk), 'joint')]:
            np.savez(path, **{**dict(risk=risk, state=state, site=site), **change})
            with self.assertRaisesRegex(ValueError, error):
                ws.read(path, ws.digest(path))

    def test_panel_roster_and_private_ledger(self):
        labels = dict(family=np.array([3, 1, 2, 5, 6]), linked=np.array([1, 1, 1, 0, 0], bool))
        panels = ws.panels(labels)
        np.testing.assert_array_equal(panels['core'] | panels['linked'] | panels['remote'], True)
        np.testing.assert_array_equal(panels['linked'], panels['F1'] | panels['F2'])
        np.testing.assert_array_equal(panels['remote'], panels['F5'] | panels['F6'])
        self.assertEqual(len(list(ws.contrasts())), 9)
        files = ws.save_private(self.root, {}, {'contrast': 1}, labels)
        for name, pin in files.items():
            self.assertEqual(ws.digest(self.root/name), pin)
            self.assertEqual((self.root/name).stat().st_mode & 0o777, 0o600)
        with gzip.open(self.root/'components.json.gz') as stream:
            self.assertEqual(json.load(stream)['paired'], {'contrast': 1})
        with self.assertRaises(FileExistsError):
            ws.save_private(self.root, {}, {}, labels)

    @patch('builtins.print')
    def test_complete_reporting_and_matched_increments(self, _print):
        labels = dict(group=np.array([0]*3+[1]*4), component=np.array([0]*3+[1]*4),
                      family=np.array([3]*3+[2]*4), linked=np.array([1]*3+[0]*4, bool),
                      y=np.zeros((7, 5), bool), contact=np.zeros((7, 5), bool))
        labels['y'][[0, 6], 2] = True
        pairs = ws.comparisons(bank(7), labels['y'], labels['group'])
        old = dict(kind=np.zeros((3, 5), int), proxy=np.zeros((3, 5, 1, 5), bool))
        old['kind'][0, 2], old['proxy'][0, 2, 0, 3] = 1, True

        def predicted(arm, files, dose):
            for seed in ws.METHODS:
                risk = np.zeros((7, 5))
                risk[0, 2] = float(arm == 'bound')
                risk[6, 2] = float(dose == 'all')
                state = np.stack([1-risk, risk, risk*0, risk*0], -1)
                yield seed, risk, state, np.tile(np.arange(4), (3, 5, 1))

        folders = {k: k for k in ws.ARMS}
        manifests = {k: dict(files={}) for k in ws.ARMS}
        with patch.object(ws, 'predictions', predicted):
            scores, n, changes, details, cases = ws.report(
                folders, manifests, ws.panels(labels), labels, pairs, old)
        self.assertEqual(n['F2']['swap_win']['n'], 3)
        self.assertNotIn('moving_joint4', n['remote'])
        self.assertEqual(scores['bound']['all']['mean']['core']['micro']['moving_joint4'], 1)
        self.assertEqual(changes['bound_all_vs_bound_remote']['6801']['remote']['miss']['gain'], 1)
        self.assertEqual(changes['bound_all_vs_geometry_all']['mean']['core']['swap_both']['gain'], 2)
        self.assertEqual(len(details), 24)
        self.assertEqual(cases['geometry_all_mean_risk'].shape, (7, 5))
        json.dumps([scores, n, changes, details], allow_nan=False)
