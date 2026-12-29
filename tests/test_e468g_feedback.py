from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68G_relations import feedback as g


class TestFeedback(unittest.TestCase):
    def test_vectorized_offline_matches_paid_reference(self):
        rng = np.random.default_rng(68)
        z = rng.uniform(.1, 2., size=(3, 9, 12, 12))
        z[-1, 0, 1, 1] = 0.
        z[:2, 1] = 0.
        ray = rng.normal(size=(9, 12, 12, 2))
        actions = rng.normal(size=(34, 2))
        actions[1] = 0.
        actual = g.bulk(z, ray, actions)
        for i in range(len(ray)):
            tile = z[:, i]
            expected = g.flags(tile, f.review(tile, ray[i], actions))
            expected['center'] = f.projected(tile[-1, 6:7, 6], ray[i, 6:7, 6], actions)[:, 0]
            for name, value in expected.items():
                np.testing.assert_array_equal(actual[name][:, i], value)

    def test_separate_missing_border_center_refutation(self):
        tiles = np.full((3, 4, 12, 12), 2.)
        tiles[0, 0, 0, 0] = .8
        tiles[2, 1, 0, 0] = 0.
        tiles[2, 2, 6, 6] = .8
        tiles[1, 3, 3, 3] = .8
        tiles[2, 3, 8, 8] = .8
        ray = np.broadcast_to([1., 0.], (4, 12, 12, 2))
        out = g.bulk(tiles, ray, np.array([[1., 0.]]))
        for key, expected in dict(hit=[0, 0, 0, 1], center=[0, 0, 1, 0], refute=[0, 0, 0, 1],
                                  missing=[0, 1, 0, 0], border=[1, 0, 0, 0], gap=[1, 1, 0, 0]).items():
            np.testing.assert_array_equal(out[key][0], expected)

    def test_training_indices_and_residual_target(self):
        data = {n: np.zeros((6, 2, 3), bool) for n in g.CHANNELS[:3]}
        data['center'] = np.zeros((6, 2), bool)
        data['center'][4, 0] = True
        data['hit'][4, 1, 0] = True
        data['refute'][4, 1, 1] = True
        data['gap'][3] = True
        y = np.array([[True, True], [False, True]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'targets.npz'
            np.savez(path, **data)
            z = g.supervision(path, np.array([4, 2]), y)
            with self.assertRaises(ValueError):
                g.supervision(path, np.array([4, -1]), y)
        self.assertEqual(z.shape, (2, 2, 3, 4))
        self.assertFalse(z[..., 2].any())
        self.assertTrue(z[0, 1, 1, 1] and z[0, 1, 1, 3])
        np.testing.assert_array_equal(z[..., 3], [[[0, 0, 0], [0, 1, 1]], [[0, 0, 0], [1, 1, 1]]])

    def test_purchased_hit_keeps_refutation_channel_open(self):
        score = np.array([[[0., 0.], [.9, 0.], [0., .8]], [[0., 0.], [0., 0.], [0., 0.]]])
        covered = np.zeros((2, 2), bool)
        self.assertEqual(g.pick(score, [0], covered)[:2], (1, 0))
        covered[0, 0] = True
        self.assertEqual(g.pick(score, [0], covered)[:2], (2, 0))

    def test_four_calls_and_two_retained_per_policy_without_private_tables(self):
        rng = np.random.default_rng(68)
        actions = rng.normal(size=(34, 3))
        actions[:, 1] = 0.
        k = np.array([[319., 0., 311.5], [0., 319., 179.5], [0., 0., 1.]])
        center = np.full((3, 1560), 5.)
        calls = []

        def buy(p):
            calls.append(p)
            tile = np.ones((3, 12, 12))
            tile[:, 6, 6] = center[:, p]
            return tile

        rows, saved = g.history(0, center, k, actions, buy, rng.random(34),
                                rng.normal(size=(34, 1560)), rng.random((34, 1560)),
                                rng.random((34, 1560, 4)))
        self.assertEqual(len(rows), 4*34*len(g.METHODS))
        self.assertEqual(len(saved), len(g.METHODS)*6)
        paid = np.asarray(calls).reshape(len(g.METHODS), 4)
        self.assertEqual(len({paid[g.METHODS.index(m), 0] for m in ('geometry', 'fixed', 'update')}), 1)
        for r in saved:
            chosen = set(paid[g.METHODS.index(r['method'])])
            self.assertEqual(len(chosen), 4)
            self.assertNotEqual(r['a'], r['b'])
            self.assertTrue({r['a'], r['b']} <= chosen)

    def test_factorized_residual_with_empty_gap(self):
        truth = np.zeros((39, 2, 5, 4), bool)
        risk = np.full((39, 2), .6)
        center = np.broadcast_to([False, True], risk.shape)
        scores = g.quality(truth, np.full(truth.shape, .5), center, risk)
        self.assertEqual(scores['gap']['positive'], 0)
        self.assertEqual(scores['gap']['frequency_brier'], 0.)
        self.assertAlmostEqual(scores['factorized']['brier'], .3**2/2)
