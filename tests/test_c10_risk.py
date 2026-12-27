"""Synthetic C10-B checks. No project observations, weights or outcomes."""
import unittest

import numpy as np
from scipy.special import expit
import torch

from experiments.E4_67C10_evidence.risk import (
    METHODS, comparisons, components, design, fit, train_basis,
)
from experiments.E4_67C10_evidence.risk_score import errors, transition
from experiments.E4_67C9_motion.metrics import LENGTH


class Risk(unittest.TestCase):
    def test_paired_mask_and_differences(self):
        y = np.array([[0, 1, -1, 1], [1, 1, -1, 0], [1, -1, -1, 0]])
        tri = np.array([[0, 1, 2]])
        length = np.tile([1., 1., 0., 2.], (3, 1))
        edge = comparisons(y, tri, length)
        self.assertEqual((len(edge.left), len(edge.a)), (7, 1))
        e = torch.full((3, 4), .1, dtype=torch.float64)
        e[y == -1] = 99
        e[0, 1] = .5
        e[1, 0] = .2
        loss = components(e, y >= 0, edge)
        np.testing.assert_allclose(loss, [(6*.01+.25+.04)/8, (.01+.16+.01)/14, .25/4])
        with self.assertRaises(ValueError):
            comparisons(y, np.array([[0, 1, 0]]), length)
        with self.assertRaises(ValueError):
            comparisons(y, tri, length+np.arange(3)[:, None])

    def test_train_only_basis_and_equal_width(self):
        rng = np.random.default_rng(3)
        for d in (3, 20):
            a = rng.normal(size=(10, d))
            b = rng.normal(size=a.shape)
            first, replace = train_basis(a, 6, b)
            self.assertEqual((10, 6), first.shape)
            train = a[:6]-a[:6].mean(0)
            norm = (train**2).sum(1).mean()
            np.testing.assert_allclose(replace @ first[:6].T,
                                       (b-a[:6].mean(0)) @ train.T/norm, atol=1e-10)
            a[6:] *= -4.
            np.testing.assert_array_equal(first[:6], train_basis(a, 6)[0][:6])

    def test_inputs_and_inference(self):
        rng = np.random.default_rng(4)
        def sample(n):
            return rng.normal(size=(9, 4, n))
        a = np.tile([[0., 0., 1.], [1., 0., 0.], [0., 0., 0.], [1., 0., 1.]], (9, 1, 1))
        geo = dict(actions=a, local=sample(5), last=sample(2),
                   velocity=sample(1)[:, :, 0], accel=sample(1)[:, :, 0])
        geo['velocity'][1] = np.nan
        ext = {k: rng.normal(size=(9, 8)) for k in
               ('H_local', 'H_global', 'H_shift', 'template_local', 'Z_local', 'address')}
        rgb = {k: rng.normal(size=(9, 5)) for k in ('B_raw_local', 'B_motion_local')}
        y = rng.integers(0, 2, size=(6, 4))
        y[:, 2] = -1
        edges = comparisons(y, np.arange(6).reshape(2, 3), np.linalg.norm(a[:6], axis=-1))
        rows = list(design(geo, ext, rgb, 6))
        self.assertEqual(tuple(r[0] for r in rows), METHODS)
        self.assertEqual(len({(x.shape, h.shape) for _, x, h, _ in rows}), 1)
        _, x, h, alt = rows[-1]
        s, loss, weights = fit(x, h, alt, y, edges, 453, 'paired', steps=3)
        x[6:] = x[6:, ::-1].copy()
        rev, loss2, state2 = fit(x, h, alt, y, edges, 453, 'paired', steps=3)
        for k in ('', '_replace'):
            np.testing.assert_allclose(s[k], rev[k][:, ::-1], atol=1e-10)
        np.testing.assert_array_equal(loss, loss2)
        for k in weights:
            np.testing.assert_array_equal(weights[k], state2[k])
        _, loss3, _ = fit(x, h, alt, y, edges, 453, 'brier', steps=3)
        np.testing.assert_array_equal(loss[0], loss3[0])
        self.assertGreater(abs(loss[2, 0]-loss3[2, 0]), 1e-10)

    def test_all_eligible_changes_and_brier_identity(self):
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, size=(2, 3, 34))
        gate = np.ones_like(y, dtype=bool)
        y[0, 0, 4] = 2
        gate[1, 2, 19] = False
        a = rng.normal(size=y.shape)
        b = rng.normal(size=y.shape)
        mask = gate & (y != 2) & (LENGTH > 0)
        result = errors(a, y, gate)
        edges = comparisons(np.where(mask, y, -1).reshape(6, -1),
                            np.arange(6).reshape(2, 3), np.tile(LENGTH, (6, 1)))
        loss = components(torch.from_numpy((expit(a)-y).reshape(6, -1)),
                          mask.reshape(6, -1), edges)
        np.testing.assert_allclose(loss, [result['permutation_brier'][0],
                                          result['half_pair_mse'], result['quarter_rectangle_mse']])
        pair = transition(a, b, y, gate, ['A', 'B'])
        self.assertAlmostEqual(pair['brier_delta'], loss[0].item()-errors(
            b, y, gate)['permutation_brier'][0])
        self.assertAlmostEqual(pair['brier_delta'], pair['mean_square_increment']+pair['cross_term'])


if __name__ == '__main__':
    unittest.main()
