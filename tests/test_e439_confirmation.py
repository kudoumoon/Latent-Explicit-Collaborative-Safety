"""E4.35 public scores and synthetic fixtures only. No confirmation rendering."""
from contextlib import contextmanager
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_35_pose import score as development
from experiments.E4_39_confirmation import score

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'E4 v1'))
try:
    from experiments.E4_39_confirmation import run
finally:
    sys.path.pop()


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / 'docs/goal/E4_35/data/scores.jsonl'
        if run.file_hash(path) != '19c780e7d9cc6c0219d5821eac5b2f0b41b9b9aeb6d4df2721d42f911d72b207':
            raise ValueError('development archive changed')
        cls.rows = [json.loads(line) for line in path.read_bytes().splitlines()]

    def test_identical_to_frozen_development_verdict_and_metrics(self):
        expected = development.summarize(self.rows)
        actual = score.summarize(self.rows, development.SEEDS)
        self.assertEqual(expected, {k: actual[k] for k in expected})
        self.assertTrue(actual['passed'])
        self.assertEqual(actual['layout_excess']['count'], 0)

    def test_one_layout_many_excesses_and_failed_controls(self):
        rows = list(self.rows)
        for i in (2, 3, 4):
            rows[i] = dict(rows[i], main=dict(rows[i]['main'], over_limit=True))
        rows[1] = dict(rows[1], main=rows[0]['main'])
        twin = next(r for r in rows if r['group'] == 'translated_pair')
        rows[twin['index']] = dict(twin, estimate_sha256='synthetic-mismatch')
        actual = score.summarize(rows, development.SEEDS)
        self.assertEqual(actual['layout_excess']['affected'], [development.SEEDS[0]])
        self.assertFalse(actual['gates']['twins'])
        self.assertFalse(actual['gates']['blank'])
        self.assertFalse(actual['passed'])
        self.assertEqual(development.summarize(rows)['gates'], actual['gates'])

    def test_complete_census_required_even_with_valid_count(self):
        with self.assertRaises(ValueError):
            score.summarize(self.rows[:-1], development.SEEDS)
        rows = list(self.rows)
        rows[3] = dict(rows[2], index=3)
        with self.assertRaisesRegex(ValueError, 'wrong case at 3'):
            score.summarize(rows, development.SEEDS)

    def test_scaled_thresholds_on_repeated_old_scores_with_dummy_ids(self):
        # Duplicated fixtures exercise boundary counts only, never scientific estimates.
        ids = tuple(range(-60, 0))
        rows = []
        for seed in ids:
            for row in self.rows[:102]:
                rows.append(dict(row, index=len(rows), seed=seed))
        missing = self.rows[1]['main']
        for r in rows:
            if (r['group'], r['sign'], r['tick']) == ('open', -1, 8) and r['seed'] < -55:
                r['main'] = missing
            if r['group'] == 'penetration_yaw' and r['seed'] < -55:
                r['main'] = missing
        report = score.summarize(rows, ids)
        self.assertEqual(report['command_counts']['open_-1'], dict(free=55, n=60, minimum=55))
        self.assertEqual(report['by_group']['penetration_yaw']['pooled']['all']['main']['measured'], 110)
        self.assertTrue(report['passed'])
        for r in rows:
            if r['seed'] == -55 and r['sign'] == -1 and r['group'] in ('penetration_yaw', 'open'):
                r['main'] = missing
        failed = score.summarize(rows, ids)
        self.assertFalse(failed['passed'])
        self.assertEqual({k for k, v in failed['gates'].items() if not v},
                         {'open_-1', 'penetration_yaw_coverage', 'penetration_yaw_decision'})

    def test_exact_unconditional_upper_bound(self):
        self.assertAlmostEqual(score.upper95(0, 60), .0487029133100975)
        self.assertEqual(score.upper95(60, 60), 1.)
        self.assertAlmostEqual(score.upper95(1, 2)**2, .95)
        with self.assertRaises(ValueError):
            score.upper95(61, 60)


class Integrity(unittest.TestCase):
    def test_each_estimate_uses_only_three_read_only_arrays(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        depth = np.ones((2, 3))
        frame.setflags(write=False)
        depth.setflags(write=False)
        history = dict.fromkeys(run.scene.WORLDS, frame)
        sensor = dict.fromkeys(run.scene.WORLDS, depth)
        future = {(s, group): np.stack([frame]*17) for s in (-1, 1) for group in run.cal.COMMANDS}
        output = StringIO()

        def observer(previous, ranges, target):
            self.assertIs(previous, frame)
            self.assertIs(ranges, depth)
            self.assertFalse(any(a.flags.writeable for a in (previous, ranges, target)))
            return dict(synthetic=True)

        with patch.object(run, 'inputs', return_value=({}, future, history, sensor)), \
                patch.object(run.scene.base, '_room', return_value=SimpleNamespace(near=.7)), \
                patch.object(run.scene.base, '_textures', return_value=None), \
                patch.object(run.cal, 'render', side_effect=lambda *args: frame.copy()), \
                patch.object(run.pose, 'estimate', side_effect=observer) as estimate, \
                patch.object(development, 'score_frame') as scorer:
            audit = run.measure(-1, 0, output)
            self.assertEqual(estimate.call_count, 102)
            scorer.assert_not_called()
        predictions = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([p['target'] for p in predictions], audit['targets'])
        self.assertEqual(set(predictions[0]), {'history', 'depth', 'target', 'estimate', 'seconds',
                                              'estimate_sha256', 'index'})

    def test_frozen_sources_and_design(self):
        self.assertEqual(len(run.sources()), len(run.PINS))
        with patch.dict(run.PINS, {run.pose: 'synthetic-mismatch'}):
            with self.assertRaisesRegex(ValueError, 'frozen source'):
                run.sources()

    def test_once_applies_across_runs(self):
        with TemporaryDirectory() as folder:
            stage = Path(folder)
            first, second = [stage / f'run_{pos}' / 'data' for pos in (1, 2)]
            for root in (first, second):
                root.mkdir(parents=True)
            run.claim(first, stage)
            with self.assertRaises(FileExistsError):
                run.claim(second, stage)
            self.assertIn('run_1', (stage / 'started.once').read_text())

    @contextmanager
    def fixture(self, wrong_target=False):
        room = SimpleNamespace(near=.697, half_width=1.95, front=1.9, ceiling=2.6, end=.485)
        missing = dict(pose=None, raw=None, reason='synthetic_missing')
        estimate = dict(main=missing, baseline=missing)
        count = score.PER_LAYOUT
        with TemporaryDirectory() as folder, patch.object(score, 'SEEDS', (-1,)), \
                patch.object(score, 'TOTAL', count), patch.object(run.scene.base, '_room', return_value=room):
            root = Path(folder)
            audit = dict(seed=-1, first=0, count=count, targets=list(range(count)), origin='o', sensor='s')
            preds = [dict(index=i, history='o', depth='s', estimate=estimate, target=i, seconds=0.,
                          estimate_sha256=run.digest(run.canonical(estimate).encode())) for i in range(count)]
            if wrong_target:
                preds[3]['target'] = 2
            run.write(root, 'inputs.jsonl', [audit])
            run.write(root, 'predictions.jsonl', preds)
            seal = dict(count=count, inputs=run.file_hash(root / 'inputs.jsonl'),
                        predictions=run.file_hash(root / 'predictions.jsonl'))
            run.write(root, 'seal.json', seal)
            yield root, seal

    def test_lineage_and_seal_before_scoring(self):
        with self.fixture() as (root, seal):
            rows, times = run.read_scores(root, seal)
            self.assertEqual(len(rows), 102)
            self.assertEqual(len(times), 102)
            self.assertEqual(rows[0]['main']['decision'], 'UNKNOWN')
            with (root / 'predictions.jsonl').open('a') as f:
                f.write('\n')
            with patch.object(development, 'score_frame') as scorer:
                with self.assertRaisesRegex(ValueError, 'sealed records'):
                    run.read_scores(root, seal)
                scorer.assert_not_called()
        with self.fixture(wrong_target=True) as (root, seal):
            with self.assertRaisesRegex(ValueError, 'lineage'):
                run.read_scores(root, seal)


if __name__ == '__main__':
    unittest.main()
