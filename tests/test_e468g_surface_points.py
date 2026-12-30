"""Independent G9 scorer checks. All inputs are synthetic."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68G_relations import surface, surface_points as score
from experiments.E4_68G_relations.shared_points import SharedPoints, point_stats


def shared(g, n):
    # Public test counts match support.py. No real pixels or poses enter the fixture.
    j = np.arange(n)
    xy = np.column_stack((j % 52, j // 52)) * 12 + 1
    if g == 0:
        xy[:2] += 5
    active = np.ones((3, n), bool)
    if g in (0, 1):
        active[:, :min(n, 504 - g*449)] = False
    gap = np.zeros((3, 34, n))
    gap[0, 2] = .02
    return SharedPoints(g, j, gap-.001, gap+.001, np.arange(2, 34).reshape(16, 2),
                        np.ones(n, bool), np.column_stack((xy, np.ones(n))), active)


class TestSurfaceDistance(unittest.TestCase):
    def test_first_second_rest_and_turn(self):
        # One moving observer. Give the relative path explicitly, then add
        # the observer's motion to form the network's cumulative offsets.
        a = np.array([[[2., 0., 0.]]])
        start = np.array([[[1., 2., 0.], [3., 2., 0.], [1., 1., 0.],
                           [2., 0., 0.], [0., 1., 0.]]])
        mid = np.array([[[-1., 2., 0.], [3., 1., 0.], [1., 1., 0.],
                         [1., 0., 0.], [1., 1., 0.]]])
        end = np.array([[[-2., 3., 0.], [-1., 1., 0.], [1., 1., 0.],
                         [1., 1., 0.], [1., .25, 0.]]])
        knots = np.stack((mid - start + .5*a, end - start + a), axis=2)
        result = score.swept(start, a, knots)
        np.testing.assert_allclose(result[0, 0], [2., 1., np.sqrt(2.), 1., 1.], atol=1.e-14)
        self.assertEqual(result.dtype, np.float64)

    def test_cumulative_endpoint_and_torch_agreement(self):
        # Terminal displacement -0.75 m must not be added to midpoint -0.4 m.
        rest = np.zeros((1, 1, 3))
        d = score.swept(np.array([[[1., 0., 0.]]]), rest,
                        np.array([[[[-.4, 0., 0.], [-.75, 0., 0.]]]]))
        self.assertEqual(d.item(), .25)
        rng = np.random.default_rng(6802)
        xyz, action, motion = [rng.normal(size=shape).astype(np.float32) for shape in
                               ((3, 19, 3), (3, 34, 3), (3, 19, 2, 3))]
        action[:, 1] = 0.
        motion[:, 0] = 0.
        expected = surface.swept(*[torch.as_tensor(x, dtype=torch.float64)
                                   for x in (xyz, action, motion)])
        observed = score.swept(xyz, action, motion)
        np.testing.assert_allclose(observed, expected.numpy(), rtol=0., atol=2.e-14)

    def test_per_history_intrinsics_and_tilted_plane(self):
        k = np.array([[[2., 0., 1.], [0., 4., 2.], [0., 0., 1.]],
                      [[4., 0., 1.], [0., 4., 2.], [0., 0., 1.]]])
        pose = np.broadcast_to(np.eye(4), (2, 4, 4))
        # First projection removes camera y. Second averages x and z.
        plane = np.array([np.diag([1., 0., 1.]), [[.5, 0., .5], [0., 1., 0.], [.5, 0., .5]]])
        xy = np.array([[3., 6.], [1., 2.]])
        points = score.project(xy, np.array([2., 4.]), k, pose, plane)
        np.testing.assert_allclose(points, [[[2., 0., 2.], [0., 0., 4.]],
                                            [[1.5, 2., 1.5], [2., 0., 2.]]])
        np.testing.assert_allclose(points, score.project(xy, [[2., 4.], [2., 4.]], k, pose, plane))

    def test_seed_mean_is_per_distance_before_interval_scoring(self):
        p = shared(0, 1)
        x = np.zeros((3, 1560, 3))
        x[..., 0] = 1.
        action = np.zeros((3, 34, 3))
        action[:, 2, 0] = .6
        predictions = {}
        # The zero-motion seed is on the opposite side of the target interval.
        # This distinguishes averaging distances first from averaging absolute errors.
        for seed, motion in zip(score.SEEDS, (-1., 0., 1.)):
            m = np.zeros((3, 1560, 2, 3))
            m[0, 0, :, 0] = [.5*motion, motion]
            predictions[f'surface_{seed}'] = (m, np.zeros_like(m))
        data = score.parent_scores('surface', predictions, p, x, x[:, :1]*2., action)
        actual = data['surface']['center']['double']['mae_mm']
        # History 0 distances across seeds are (0,.4,1) for action 2
        # and (0,1,1) for action 3. Other histories have .4 and 1.
        contrast = (1.4/3 - .4) - (2./3 - 1.)
        expected = 1000 * (abs(contrast - .02) - .004) * 2 / 48
        self.assertAlmostEqual(actual, expected, 11)
        means = [data[f'surface_{s}']['center']['double']['mae_mm'] for s in score.SEEDS]
        self.assertFalse(np.isclose(actual, np.mean(means)))
        self.assertNotEqual(actual, data['surface']['measured']['double']['mae_mm'])
        self.assertNotEqual(actual, data['surface']['pixel']['double']['mae_mm'])
        self.assertEqual(data['surface']['pixel']['double']['n'], 48)


class TestSurfaceSeal(unittest.TestCase):
    def test_all_artifacts_verified_before_opening_labels(self):
        with TemporaryDirectory() as t, patch.object(score, 'load_score_points') as open_labels:
            root = Path(t)
            public = root/'public.npz'
            public.write_bytes(b'synthetic public')
            files = {}
            for mode in score.MODES:
                for seed in score.SEEDS:
                    name = f'{mode}_{seed}.npz'
                    (root/name).write_bytes(b'predict')
                    files[name] = score.digest(root/name)
            pin = score.digest(public)
            info = dict(public=pin, files=files, modes=score.MODES, seeds=score.SEEDS)
            (root/'done.json').write_text(json.dumps(info))
            with patch.object(score, 'PUBLIC', pin):
                self.assertEqual(score.verify(root, public)['files'], files)
                (root/'single_6803.npz').write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError, 'trained file digest'):
                    score.main(root, root, public, root)
            open_labels.assert_not_called()

    def test_planarity_and_purchase_footprint(self):
        with TemporaryDirectory() as t, patch.object(score, 'MODES', ('surface',)), \
                patch.object(score, 'SEEDS', (6801,)):
            path = Path(t)/score.FIRST
            plane = np.broadcast_to(np.diag([1., 1., 0.]), (39, 3, 3))
            u = np.zeros(score.SHAPE, np.float32)
            v = u.copy()
            v[0, :4, 1, 0] = .2
            np.savez(path, motion=u, measured_motion=v)
            self.assertEqual(list(score.load_predictions(Path(t), plane)), ['surface_6801'])
            v[1, 0, 0, 2] = .1
            np.savez(path, motion=u, measured_motion=v)
            with self.assertRaisesRegex(ValueError, 'nonplanar'):
                score.load_predictions(Path(t), plane)
            v[1] = 0.
            v[0, 4, 0, 0] = .1
            np.savez(path, motion=u, measured_motion=v)
            with self.assertRaisesRegex(ValueError, 'four changed'):
                score.load_predictions(Path(t), plane)

    def test_parent_macro_matched_omissions_and_denominators(self):
        prototype = [point_stats(np.zeros((3, 34, 1560)), shared(g, 448 + int(g < 5)))
                     for g in range(13)]
        rows = {name: {stage: deepcopy(prototype) for stage in score.STAGES}
                for name in (*score.MODES, 'surface_6801')}
        for g, item in enumerate(rows['surface']['center']):
            item['double']['mae_mm'] = 30. if g == 0 else 0.
        result = score.aggregate(rows)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['counts']['points'], 5829)
        self.assertEqual(result['counts']['other_center_points'], 504)
        self.assertEqual(result['zero']['double']['n'], 5829 * 48)
        methods = result['methods']
        self.assertAlmostEqual(methods['surface']['center']['double']['mae_mm'], 30. / 13)
        self.assertNotIn('parent_mm', methods['surface_6801']['center']['double'])
        comparison = result['paired']['depth']['double']
        self.assertEqual(comparison['reversed_omissions'], [1])
        self.assertEqual(comparison['higher'], 1)
        self.assertEqual(comparison['lower'], 12)
        rows['depth']['pixel'][5]['delta']['n'] -= 1
        with self.assertRaisesRegex(ValueError, 'support changed'):
            score.aggregate(rows)


if __name__ == '__main__':
    unittest.main()
