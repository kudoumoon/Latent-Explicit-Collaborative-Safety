"""M3 interaction checks, including replay against the original aggregate scorer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import dose_interaction as interaction
from experiments.E4_68M_relations import wide_score as ws


class Interaction(unittest.TestCase):
    def test_unequal_components_and_exact_tied_counts(self):
        n = np.array([1, 10, 10, 0])
        sums = np.zeros((2, 3, 4, 4))
        sums[0, 0, 0] = [0, 0, 1, 0]
        sums[0, 1, 0] = [1, 2, 2, 0]
        sums[1, 0, 0] = [0, 0, 2, 0]
        sums[1, 1, 0] = [0, 3, 3, 0]
        row = interaction.contrast(n, sums, 1, 0)
        self.assertAlmostEqual(row['geometry'], 1.3/3)
        self.assertAlmostEqual(row['bound'], .4/3)
        self.assertAlmostEqual(row['interaction'], -.3)
        self.assertEqual([row[k] for k in ('negative', 'zero', 'positive')], [1, 1, 1])
        empty = interaction.contrast(n*0, sums*0, 1, 0)
        self.assertIsNone(empty['interaction'])
        self.assertEqual(empty['zero'], 0)

    def test_tied_swap_and_malformed_matches(self):
        y = np.zeros((3, 4), bool)
        y[0, 2] = True
        labels = dict(y=y, contact=np.zeros_like(y), group=np.zeros(3), family=np.ones(3),
                      component=np.zeros(3), swap=np.array([[0, 2, 1, 2], [0, 2, 2, 2]]),
                      alt=np.array([[0, 2, 0, 3]]))
        p = np.zeros((2, 3, 4, *y.shape))
        p[..., 0, 2] = p[..., 1, 2] = .5
        report = interaction.outcomes(labels, p)
        self.assertEqual(report['swap_win'][1][0, 0, 0].tolist(), [False, True])
        self.assertEqual(report['swap_both'][1][0, 0, 0].tolist(), [False, True])
        self.assertTrue(report['alt_win'][1].all())
        self.assertEqual(report['original_miss'][1].size, 0)
        for pair in [[0, 2, 1, 3], [0, 2, -1, 2], [1, 2, 0, 2]]:
            with self.assertRaises(ValueError):
                interaction.outcomes(dict(labels, swap=np.array([pair])), p)

    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        folder, out = root/'score with spaces', root/'result'
        folder.mkdir()
        out.mkdir()
        lengths = [3]*15+[4, 3, 3]
        group = np.repeat(np.arange(len(lengths)), lengths)
        labels = dict(family=np.repeat([3]*4+[1]*11+[2, 5, 6], lengths),
                      group=group, component=group, parent=group, asset=group)
        labels['fold'], labels['linked'], _ = ws.partition.design(labels)
        y = np.zeros((len(group), 4), bool)
        y[::3, 2] = y[0, 0] = True
        contact = np.zeros_like(y)
        contact[0, 3] = True
        labels.update(y=y, contact=contact)
        bank = np.tile([[1., 0., 0.], [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]],
                       (len(y), 1, 1))
        pairs = ws.comparisons(bank, y, group)
        old = dict(kind=np.zeros((12, 4), int), proxy=np.zeros((12, 4, 1, 5), bool))
        picks = np.tile(np.arange(4), (12, 4, 1))
        subsets = ws.panels(labels)
        scores, denominators, cases = {}, {}, dict(**labels, **pairs)
        rng = np.random.default_rng(33)
        for arm in interaction.ARMS:
            scores[arm] = {}
            for dose in interaction.DOSES:
                scores[arm][dose] = {}
                pred = rng.random((3, *y.shape), dtype=np.float32).astype(float)
                avg = pred.mean(axis=0).astype(np.float32).astype(float)
                for seed, risk in zip(ws.METHODS, [*pred, avg], strict=True):
                    cases[f'{arm}_{dose}_{seed}_risk'] = risk
                    values, rank = ws.measurements(labels, pairs, old, risk, picks)
                    panels = scores[arm][dose][seed] = {}
                    for key, mask in subsets.items():
                        panels[key], denominators[key], _ = ws.summarize(values, group, mask)
        np.savez(folder/'cases.npz', **cases)
        meta = dict(dataset=ws.wide.DATA, group=ws.wide.GROUP, target=ws.TARGET,
                    order_m=ws.ORDER, seeds=ws.SEEDS, doses=ws.DOSES, steps=ws.wide.STEPS,
                    threshold=.5, script=ws.digest(Path(ws.__file__)), scores=scores,
                    roster={k: dict(histories=int(m.sum())) for k, m in subsets.items()},
                    denominators=denominators, files={'cases.npz': ws.digest(folder/'cases.npz')})
        manifest = folder/'done.json'
        manifest.write_text(json.dumps(meta))
        (out/'dependencies').write_text(f'{ws.digest(manifest)}  {manifest}\n')
        return out, folder, y.shape, meta, cases

    def test_end_to_end_replays_macro_and_keeps_the_component_table_private(self):
        out, folder, shape, meta, _ = self.fixture()
        with patch.object(ws, 'SHAPE', shape):
            interaction.main(out, folder)
        result = json.loads((out/'done.json').read_bytes())
        for key in ('core', 'F1', 'remote', 'all'):
            for seed in ws.METHODS:
                for metric in ('miss', 'brier', 'swap_win', 'alt_both', 'original_false_free'):
                    def macro(arm, dose):
                        return meta['scores'][arm][dose][seed][key]['macro'][metric]
                    row = result['results'][key]['all'][seed][metric]
                    self.assertAlmostEqual(row['interaction'],
                                           (macro('bound', 'all')-macro('bound', 'core'))
                                           - (macro('geometry', 'all')-macro('geometry', 'core')))
                    n = result['denominators'][key][metric]['components']
                    self.assertEqual(row['negative']+row['zero']+row['positive'], n)
        self.assertIsNone(result['results']['F1']['remote']['mean']['false_contact']['interaction'])
        dest = out/'components.npz'
        self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
        self.assertEqual(result['files'][dest.name], ws.digest(dest))
        with np.load(dest) as data:
            self.assertEqual(data['F1_original_brier_sum'].shape, (2, 3, 4, 11))
            self.assertNotIn('group', data.files)

    def test_rejects_replacement_score_cases_and_seed_mean(self):
        out, folder, shape, _, cases = self.fixture()
        with patch.object(ws, 'SHAPE', shape):
            cases['bound_all_mean_risk'][0, 0] = 0.
            with self.assertRaisesRegex(ValueError, 'seed mean'):
                interaction.risks(cases)
        (folder/'cases.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'case hash'):
            interaction.receipt(out, folder)
        (folder/'done.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'score receipt'):
            interaction.receipt(out, folder)
