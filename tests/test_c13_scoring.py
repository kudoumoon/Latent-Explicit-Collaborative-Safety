"""Synthetic checks for the sealed C13-B3 evaluator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C9_motion.metrics import _rectangles, _summary
from experiments.E4_67C13_applicability import scoring as s


class ScoringTests(unittest.TestCase):
    def test_order_is_separate_from_threshold(self):
        x = np.array([[0., -1.], [-1., -2.], [1., 0.], [s.TOL, 0.],
                      [-s.TOL, 0.], [0., -s.TOL/2], [-2., 1.]])
        result = s.pair_outcomes(x)
        self.assertEqual([v.sum() for v in result.values()], [3, 3, 1, 2])
        np.testing.assert_array_equal(result['both_correct'], [1, 0, 0, 0, 0, 1, 0])

    def test_balanced_hierarchy_and_paired_leave(self):
        # In scene 0 the first group's two units average 1/4, group 1 gets 1.
        units = np.array([0, 0, 1, 3, 6, 9])
        scenes = np.array([0, 0, 1, 2])
        new = np.array([0, 1, 0, 1, 0, 1], bool)
        old = np.array([1, 1, 0, 0, 1, 0], bool)
        ids, r = s.by_scene([new, old], units, scenes)
        np.testing.assert_array_equal(ids, [0, 1, 2])
        np.testing.assert_allclose(r[:, 0], [.625, 0., 1.])
        report = s.paired(dict(across=r[:, 0]), dict(across=new),
                          (dict(across=r[:, 1]), dict(across=old)))
        self.assertEqual(report['across'], dict(gain=2, loss=2))
        np.testing.assert_allclose(report['leave']['across'], [-.3125, .6875])

    def test_cyclic_exchange_only_moves_last_component(self):
        arms = np.array([[5, 3, 1], [4, 0, 2]])
        part = np.arange(12.).reshape(6, 2)
        fixed = part*2
        scores = dict(m=fixed+part, m_donor1=fixed+part[[2, 3, 4, 5, 0, 1]],
                      m_donor2=fixed+part[[4, 5, 0, 1, 2, 3]])
        s.verify_exchange(scores, dict(m=part), arms)
        scores['m_donor2'][0, 0] += .001
        with self.assertRaisesRegex(ValueError, 'exchange'):
            s.verify_exchange(scores, dict(m=part), arms)

    def test_c9_rectangles_and_absolute_strata(self):
        scene = np.array([0, 0, 1, 2])
        y = np.zeros((4, 3, 34), int)
        y[:, 0, 2] = 1
        y[0, 1, 4] = 1
        y[0, 1, 15] = 2
        gate = np.ones_like(y, bool)
        gate[0, 1, 16] = False
        y[~gate] = 1
        rng = np.random.default_rng(620)
        order = rng.permutation(12).reshape(4, 3, 1)
        ix = 34*order+rng.permutation(34)
        z = rng.normal(size=(12, 34))
        rect = next(_rectangles(y, gate))[1]
        g, _, i, j, a, b = rect
        row = np.column_stack([ix[g, i, a], ix[g, j, a], ix[g, i, b], ix[g, j, b]])
        rows = dict(main=row, across=row[:, :2], within=row[:, [0, 2]])
        units = s.levels(ix, scene, rows)
        masks = dict(dynamic=gate & (y == 1), free=(y == 0) & (s.LENGTH > 0),
                     contact=y == 2, navigation=~gate, stop=np.broadcast_to(s.LENGTH == 0, y.shape))
        data = dict(ix=ix, y=y, scene=scene)
        r, rates, _, raw, alarms = s.evaluate(z, data, masks, rows, rect, units)
        x = z.ravel()[ix]
        expected = _summary(x, rect, False, False, scene, 12)
        for key in ('primary', 'four_correct'):
            self.assertEqual(r['main'][key], expected['counts'][key])
            np.testing.assert_allclose(rates[key], [v[key] for v in expected['by_scene']])
        self.assertEqual(len(raw['brier']), y.size-12-2)
        self.assertEqual(sum(sum(c) for c in alarms.values()), (x >= 0).sum())
        s.statistics(rates)

    def test_separate_files_bound_to_receipt(self):
        # Synthetic dispatch only. Baseline reproduction needs the real, sealed G.
        y = np.zeros((30, 3, 34), int)
        y[:, 0, 2] = 1
        ix = np.arange(y.size).reshape(y.shape)
        gate = np.ones_like(y, bool)
        data = dict(ix=ix, y=y, scene=np.arange(30) % 22, gate=gate)
        masks = dict(dynamic=y == 1, free=(y == 0) & (s.LENGTH > 0),
                     contact=y == 2, navigation=~gate, stop=np.broadcast_to(s.LENGTH == 0, y.shape))
        rect = next(_rectangles(y, gate))[1]
        g, _, i, j, a, b = rect
        row = np.column_stack([ix[g, i, a], ix[g, j, a], ix[g, i, b], ix[g, j, b]])
        rows = dict(main=row, across=row[:, :2], within=row[:, [0, 2]])
        reference = np.zeros((90, 34))
        scores = dict(G=reference, across_motion=reference, dual_motion=reference,
                      dual_H_1051=np.where(y == 1, 1., -1.).reshape(90, 34))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                s, 'sealed', return_value=(scores, {})), patch.object(
                s, 'cohort', return_value=(data, masks, rows, rect)), patch.object(s, 'verify_g'):
            out = Path(tmp)
            s.main(out, None, 'synthetic', None, None)
            receipt = json.loads((out/'done.json').read_text())
            for field, ext in [('private', 'npz'), ('summary', 'json'), ('scenes', 'json')]:
                self.assertEqual(s.digest(out/f'{field}.{ext}'), receipt[field])
            summary = json.loads((out/'summary.json').read_text())
            model = summary['models']['dual_H_1051']
            self.assertEqual(model['vs_motion']['four_correct'], dict(gain=len(row), loss=0))
            self.assertEqual(model['main']['primary'], len(row))
            with np.load(out/'private.npz', allow_pickle=False) as f:
                self.assertTrue(f['dual_H_1051__main'][:, 3].all())
            with self.assertRaises(FileExistsError):
                s.main(out, None, 'synthetic', None, None)

    def test_complete_blind_schema_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'exit').write_text('0\n')
            cols = {f'{m}_{k}': dict(inputs=v) for k, v in s.variants() for m in s.MODES}
            audit = s.dump(d/'fits.json', dict(stats=cols))
            z = np.zeros((90, 34))
            scores = dict.fromkeys(['G', *cols], z)
            parts = {}
            for key in cols:
                if key.endswith(('_terminal', '_refit', '_pre')):
                    continue
                parts[key] = z
                for i in (1, 2):
                    scores[f'{key}_donor{i}'] = z
                if not key.endswith('_motion') and '_pool_' not in key:
                    parts[key+'_time'] = np.zeros((90, 34, 2, 2))
            blobs = dict(logits=scores, components=parts, weights=dict(w=z))
            hashes = {}
            for k, values in blobs.items():
                p = d/(k+'.npz')
                np.savez_compressed(p, **values)
                hashes[k] = s.digest(p)
            pin = s.dump(d/'done.json', dict(margin=s.MARGIN, rays=s.D0, model=s.D2,
                                             roster=s.D3, audit=audit, **hashes))
            got, swap = s.sealed(d, pin)
            self.assertEqual((len(got), len(swap)), (85, 26))
            with (d/'logits.npz').open('ab') as f:
                f.write(b'x')
            with self.assertRaisesRegex(ValueError, 'digest'):
                s.sealed(d, pin)


if __name__ == '__main__':
    unittest.main()
