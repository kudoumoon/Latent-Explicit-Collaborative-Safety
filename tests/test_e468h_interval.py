"""Synthetic single-ticket checks against the original F service."""
import unittest

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68H_relations.interval import measure


class TestInterval(unittest.TestCase):
    def setUp(self):
        self.tile = np.zeros((3, 12, 12))
        self.rays = np.zeros((12, 12, 2))
        self.rays[..., 0] = 1.
        self.actions = np.zeros((34, 2))
        self.actions[0, 0] = 1.

    def test_strict_radius_continuous_sweep_and_shared_midpoint(self):
        self.tile[2, 6, :5] = [.25, .5, .75, .199, np.nextafter(.199, 0.)]
        out = measure(self.tile, self.rays, self.actions)
        for key, arr in out.items():
            self.assertEqual(arr.shape, (34, 2, 3, 12, 12))
            self.assertEqual(arr.dtype, np.float32 if key == 'gap' else np.bool_)
        np.testing.assert_array_equal(out['conflict'][0, :, 2, 6, :3],
                                      [[1, 1, 0], [0, 1, 1]])
        np.testing.assert_allclose(out['gap'][0, :, 2, 6, :3],
                                   [[-.199, -.199, .051], [.051, -.199, -.199]])
        np.testing.assert_array_equal(out['conflict'][1, :, 2, 6, 3:5], [[0, 1], [0, 1]])
        self.assertTrue(np.isposinf(out['gap'][:, :, self.tile == 0]).all())
        self.assertFalse(out['moving'].any())

    def test_local_clear_does_not_erase_other_sources_or_new_conflict(self):
        self.tile[0, 6, [2, 6]] = .70
        self.tile[1, 6, 6] = .78
        self.tile[2] = .78 + f.PASS_M
        self.tile[2, 5, 1] = .50
        out = measure(self.tile, self.rays, self.actions)
        self.assertEqual(np.argwhere(out['cleared']).tolist(), [[0, 1, 0, 6, 6]])
        self.assertFalse(out['unknown'].any())
        self.assertTrue(out['conflict'][0, 1, 0, 6, 2])
        self.assertTrue(out['conflict'][0, 1, :, 6, 6].all())

    def test_window_edges_missing_overlap_and_intermediate_clear(self):
        self.tile[0, 5, [0, 3, 5, 8]] = .25
        self.tile[1:] = 2.
        self.tile[2, 4, 4] = 0.
        self.tile[2, 5, 8] = .25
        out = measure(self.tile, self.rays, self.actions)
        self.assertFalse(out['cleared'].any())
        self.assertEqual(np.argwhere(out['unknown']).tolist(),
                         [[0, 0, 0, 5, x] for x in (0, 3, 5)])
        self.tile[2, 4, 4] = 2.
        updated = measure(self.tile, self.rays, self.actions)
        self.assertEqual(np.argwhere(updated['cleared']).tolist(),
                         [[0, 0, 0, 5, x] for x in (3, 5)])
        self.assertEqual(np.argwhere(updated['unknown']).tolist(), [[0, 0, 0, 5, 0]])

    def test_apparent_velocity_requires_both_endpoints_and_relative_time(self):
        self.tile[0, 6, :4] = [1.25, 0., .25, .25]
        self.tile[2, 6, :4] = [.75, .75, 0., .75]
        out = measure(self.tile, self.rays, self.actions)
        self.assertFalse(out['moving'][:, :, :2].any())
        self.assertFalse(out['moving'][:, :, 2, 6, 1:].any())
        self.assertFalse(out['conflict'][1, :, 2, 6, 0].any())
        np.testing.assert_array_equal(out['moving'][:2, :, 2, 6, 0], [[1, 0], [0, 1]])

    def test_full_path_matches_f_and_candidate_order(self):
        rng = np.random.default_rng(6804)
        tile = rng.uniform(.05, 1.2, self.tile.shape)
        tile[rng.random(tile.shape) < .05] = 0.
        rays = rng.normal(size=self.rays.shape)
        actions = rng.normal(size=self.actions.shape)
        actions[-1] = 0.
        for value in (tile, rays, actions):
            value.setflags(write=False)
        out = measure(tile, rays, actions)
        rev = measure(tile, rays, actions[::-1])
        for key, value in out.items():
            np.testing.assert_array_equal(value, rev[key][::-1])
        counts = f.review(tile, rays, actions)
        paid = np.ones((12, 12), bool)
        paid[6, 6] = False
        for i, frame in enumerate(f.FRAMES):
            hits = out['conflict'][:, :, i].any(1)
            np.testing.assert_array_equal(hits[:, paid].sum(1), counts[f'extra{frame}'])
            if i < 2:
                prefix = f'{frame}_48_'
                cleared = out['cleared'][:, :, i].any(1).sum((1, 2))
                unknown = out['unknown'][:, :, i].any(1).sum((1, 2))
                np.testing.assert_array_equal(cleared, counts[prefix + 'passed'])
                np.testing.assert_array_equal(unknown, counts[prefix + 'missing']
                                              + counts[prefix + 'border'])
        velocity = 2. * (tile[2] - tile[0])[..., None] * rays
        for i, z in enumerate(tile):
            points = (z[..., None] * rays).reshape(-1, 2)
            dist = f.swept_distance(points, actions).reshape(34, 12, 12)
            gap = np.where(z > 0, dist - (f.RADIUS - .001), np.inf)
            np.testing.assert_array_equal(out['gap'][:, :, i].min(1), gap.astype(np.float32))
        dist = f.swept_distance(points, actions, velocity.reshape(-1, 2)).reshape(34, 12, 12)
        expected = (dist < .199) & (tile[0] > 0) & (tile[2] > 0)
        np.testing.assert_array_equal(out['moving'][:, :, 2].any(1), expected)

    def test_invalid_inputs_fail(self):
        for i, bad in ((0, -1.), (1, np.inf), (2, np.nan)):
            args = [x.copy() for x in (self.tile, self.rays, self.actions)]
            with self.assertRaises(ValueError):
                measure(*[x[:-1] if j == i else x for j, x in enumerate(args)])
            args[i].flat[0] = bad
            with self.assertRaises(ValueError):
                measure(*args)


if __name__ == '__main__':
    unittest.main()
