import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'experiments/E2_07_attribution'
sys.path.insert(0, str(HERE))
import attribution as a
import spare

spec = importlib.util.spec_from_file_location('attribution_cli', HERE / 'run.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def frame(depth):
    valid = np.zeros((72, 96), bool)
    valid[a.ROW, 47:50] = True
    return dict(K=np.array([[50., 0, 47.5], [0, 50., 35.5], [0, 0, 1.]]),
                camera_to_world=np.array([[0., 0, -1, 0], [-1., 0, 0, 0],
                                          [0., 1, 0, .85], [0., 0, 0, 1]]),
                eye=np.array([0., 0, .85]), depth=np.full(valid.shape, depth),
                valid=valid, rgb=np.zeros((*valid.shape, 3), np.uint8))


class Attribution(unittest.TestCase):
    def test_matches_spread_on_synthetic_stream(self):
        frames = [frame(x) for x in (.75, .76, .77, 2.5, 3.1)]
        play = a.replay(frames)
        answers, events = spare.replay([a.sense(a.project(f)[0], t) for t, f in enumerate(frames)], 'spread')
        for expected, actual in zip(events, play[2], strict=True):
            self.assertEqual(actual, {k: expected[k] for k in actual})
        self.assertEqual(events[2]['spare'], 1)
        samples = []
        for angle in (-10, 10):
            row, series = a.diagnose(play, angle, samples)
            self.assertEqual({k: row[k] for k in answers[angle]}, answers[angle])
            self.assertEqual(row['raw_n'], 15)
            self.assertEqual(series[-2]['write']['n'], 0)
            self.assertEqual(series[-1]['sensor']['n'], 0)
            self.assertEqual(series[2]['compact_primary']['t'], 2)
        points, segment, gap = samples[0]
        self.assertEqual(points.dtype, np.float64)
        self.assertEqual(points.shape, segment.shape)
        self.assertTrue(np.all(segment[:, 2] == 0))
        dot = np.sum(points * segment, axis=1).clip(0, 1)
        expected = np.linalg.norm((points - dot[:, None] * segment)[:, :2], axis=1) - .25
        np.testing.assert_allclose(expected, gap, atol=1e-15)

    def test_first_column_and_threshold(self):
        f = frame(.75)
        normal, reverse = (a.replay([f], rev) for rev in (False, True))
        self.assertEqual(f['K'][0, 2], 47.5)
        self.assertEqual(normal[1][0]['dedup'].tolist(), [47])
        self.assertEqual(reverse[1][0]['dedup'].tolist(), [49])
        np.testing.assert_array_equal(normal[0], reverse[0])
        for gap, hit in [(-.00099, False), (-.00101, True)]:
            self.assertEqual(a.nearest(np.array([0]), np.array([(.25 + gap)**2]))['hit'], hit)

    def test_repeated_losses_and_recovery(self):
        def tick(loss):
            cut = a.CHAIN.index(loss) if loss else len(a.CHAIN)
            return {k: {'hit': i < cut} for i, k in enumerate(a.CHAIN)}

        path = [tick('first_pixel'), tick(None), tick('committed')]
        result = a.transitions(path)
        self.assertEqual((result['losses'], result['recoveries']), (2, 1))
        self.assertEqual(result['pattern'], 'repeated_loss')
        self.assertEqual(a.transitions(path[:2])['pattern'], 'recovered_hit')
        self.assertEqual(a.transitions([tick('visible')])['pattern'], 'raw_insufficient')

    def test_controls(self):
        pose = [(-.2, .1, .7)]
        self.assertEqual(cli.control_poses(pose, 'opposite_turn'), [(-.2, .1, -.7)])
        self.assertEqual(cli.control_poses(pose, 'mirror'), [(-.2, -.1, -.7)])
        self.assertEqual(cli.control_poses(pose, 'zero_y'), [(-.2, 0, .7)])
        f, g = frame(.75), frame(.75)
        f['depth'][a.ROW, 47] = g['depth'][a.ROW, 49] = .4
        self.assertEqual(cli.mirror_error([f], [g])['max_m'], 0.)
        f['valid'][a.ROW, 47] = False
        self.assertEqual(cli.mirror_error([f], [g])['validity_flips'], 1)

    def test_capacity_and_exact_queries(self):
        rng = np.random.default_rng(90)
        frames = []
        for _ in range(6):
            f = frame(1.)
            f['valid'][a.ROW] = True
            f['depth'][a.ROW] = rng.uniform(.55, 1.95, 96)
            frames.append(f)
        play = a.replay(frames)
        answers, events = spare.replay([a.sense(a.project(f)[0], t) for t, f in enumerate(frames)], 'spread')
        self.assertTrue(all(e['surface'] == 48 for e in events))
        for expected, actual in zip(events, play[2], strict=True):
            self.assertEqual(actual, {k: expected[k] for k in actual})
        for angle in (-20, -15, -10, 10, 15, 20):
            row, series = a.diagnose(play, angle)
            self.assertEqual({k: row[k] for k in answers[angle]}, answers[angle])
            self.assertGreater(series[0]['update']['n'], series[0]['primary_capacity']['n'])
