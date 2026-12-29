"""Synthetic checks only. Never load archived development outcomes in tests."""
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.E4_32_interference import run


def synthetic():
    y = np.arange(192., dtype=float).reshape(12, 4, 2, 2) + 1
    return y, run.original.describe(y)[2]


class TestInterference(unittest.TestCase):
    def test_world_pairing_and_descriptive_separation(self):
        y, contrasts = synthetic()
        groups, same = run.paired(y, contrasts)
        self.assertEqual((len(groups), len(same)), (48, 48))
        for rows, pairs in [(groups, ['OR', 'LB', 'OL', 'RB']),
                            (same, ['OL', 'RB', 'OR', 'LB'])]:
            self.assertEqual([r['off_world'] + r['on_world'] for r in rows], pairs * 12)
        self.assertEqual(groups[0]['d'], [8, 8])
        self.assertEqual(groups[2]['d'], [4, 4])
        self.assertNotIn('h', same[0])
        layouts = run.by_layout(groups, same)
        self.assertEqual(layouts[0]['improved'], 1)
        self.assertEqual(layouts[0]['d'], 6)
        self.assertEqual(layouts[0]['keep'], 11.5)
        json.dumps((groups, same, layouts, run.summarize(layouts)), allow_nan=False)

    def test_contrast_order_and_invalid_evidence(self):
        y, _ = synthetic()
        y[0, 0, 0] = [1e16, 1.]
        y[0, 2, 0] = [1e16, 2.]
        contrasts = run.original.describe(y)[2]
        g = run.paired(y, contrasts)[0][0]
        self.assertNotEqual(g['dd'], g['d'][1] - g['d'][0])
        for bad in (contrasts[:-1], contrasts[:-1] + [contrasts[0]],
                    [dict(contrasts[0], dd=999.)] + contrasts[1:]):
            with self.assertRaises(ValueError):
                run.paired(y, bad)
        for bad in (-1., np.nan, np.inf):
            y[0, 0, 0, 0] = bad
            with self.assertRaises(ValueError):
                run.paired(y, contrasts)

    def test_oracle_gap_including_ties_and_asymmetric_magnitudes(self):
        for d0 in (-5., -1., 0., 2., 4.):
            for d1 in (-4., -2., 0., 1., 5.):
                g = run.group([10., 10.], [10. + d0, 10. + d1])
                self.assertEqual(g['flip'], d0*d1 < 0)
                self.assertEqual(g['h'], (abs(d0) + abs(d1) - abs(d0+d1)) / 4)
                self.assertEqual(g['h'], g['oracle_group'] - g['oracle_noise'])
        # Avoid cancellation in the absolute-value formula.
        self.assertEqual(run.group([0., 1.], [1e20, 0.])['h'], .5)

    def test_ratios_use_resampled_on_denominator_and_stop_at_zero(self):
        rows = [dict(keep=1., h=.25, d=-.5), dict(keep=3., h=0., d=1.)]
        stats = run.estimates(rows, np.array([[0, 1], [1, 1], [1, 0]]))
        np.testing.assert_allclose(stats['h_relative'], [1/16, 0., 1/16])
        np.testing.assert_allclose(stats['d_relative'], [1/8, 1/3, 1/8])
        rows[0]['keep'] = 0.
        with self.assertRaises(ValueError):
            run.estimates(rows, np.array([[0, 1], [0, 0]]))

    def test_gates_cluster_bootstrap_and_delete_one(self):
        rows = [dict(seed=i, keep=100., h=2. if i < 6 else 0., any_flip=i < 6, d=1.)
                for i in range(12)]
        result = run.summarize(rows)
        self.assertEqual(result['gates']['priority'], ['fixed', 'conditional'])
        self.assertEqual(result['flip_layouts'], list(range(6)))
        self.assertAlmostEqual(result['delete_one'][0]['h_relative'], 10 / 1100)
        self.assertEqual(result['ci95']['d'], [1., 1.])
        rows[5].update(h=0., any_flip=False)
        rows[0]['h'] = 4.
        self.assertEqual(run.summarize(rows)['gates']['priority'], ['fixed'])
        rows[5].update(h=.1, any_flip=True)
        for i in range(6):
            rows[i]['h'] = 12. if i == 0 else .1
        # Six layouts flip, but the opportunity depends on one layout.
        rows[0]['d'] = -100.
        self.assertEqual(run.summarize(rows)['gates']['priority'], [])
        rows[0]['d'] = -10.
        rows[1]['d'] = 12.
        self.assertEqual(run.summarize(rows)['gates']['priority'], [])

    def test_clip_bytes_and_both_event_ledgers(self):
        rgb = np.zeros((1, 480, 832, 3), dtype=np.uint8)
        buffer = BytesIO()
        np.savez(buffer, rgb=rgb)
        raw = buffer.getvalue()
        path = Mock()
        path.is_symlink.return_value = False
        path.read_bytes.return_value = raw
        h = run.digest(rgb.tobytes())
        pin = dict(file_sha256=run.digest(raw), rgb=h, first=h, last=h)
        self.assertEqual(run.verify_clip(path, rgb, 1, pin, [pin, pin]), pin)
        with self.assertRaises(ValueError):
            run.verify_clip(path, rgb, 1, pin, [pin, dict(pin, last='wrong')])
        with self.assertRaises(ValueError):
            run.verify_clip(path, 1-rgb, 1, pin, [pin, pin])
        path.read_bytes.return_value = raw + b'x'
        with self.assertRaises(ValueError):
            run.verify_clip(path, rgb, 1, pin, [pin, pin])

    def test_panel_rerenders_both_worlds_and_rejects_pixel_change(self):
        world = {w: {} for w in run.WORLDS}
        panel = dict(seed=1, geometry={}, past=world,
                     future={s: {'0': {}, '1': {}} for s in run.SIDES})
        histories = [dict(stage='encode', seed=1, world=w, first='origin') for w in world]
        targets = [dict(stage='target', seed=1, side=s, bit=b)
                   for s in run.SIDES for b in (0, 1)]
        records = [histories + targets, histories]
        scene = Mock()
        scene.geometry.return_value = {}
        scene.future.return_value = np.zeros((2,), dtype=np.uint8)
        with patch.dict('sys.modules', {'experiments.E4_15_revisit': SimpleNamespace(scene=scene)}), \
                patch.object(run, 'SEEDS', (1,)), patch.object(run, 'pinned', return_value=[panel]), \
                patch.object(run, 'verify_clip', return_value={'first': 'origin'}):
            self.assertEqual(len(run.verify_panel(run.ARCHIVE, records)), 8)
            self.assertEqual((scene.history.call_count, scene.future.call_count), (4, 8))
            scene.future.side_effect = [np.array([0]), np.array([1])]
            with self.assertRaisesRegex(ValueError, 'opposite wall changes'):
                run.verify_panel(run.ARCHIVE, records)


if __name__ == '__main__':
    unittest.main()
