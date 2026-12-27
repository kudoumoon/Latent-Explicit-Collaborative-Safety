"""Small numerical cross-checks without any task files."""
import unittest
import numpy as np

from experiments.E4_67C11_value.risk_train import design, METHODS
from experiments.E4_67C11_value.risk_eval import align, differences
from experiments.E4_67C11_value.ray_extract import BLOCKS


class Pipeline(unittest.TestCase):
    def test_shared_views(self):
        size = (3, 34)
        rng = np.random.default_rng(12)
        geo = dict(actions=rng.normal(size=(*size, 3)), local=rng.normal(size=(*size, 200)),
                   velocity=rng.normal(size=size), accel=rng.normal(size=size))
        x = {k: rng.normal(size=(*size, d)) for k, d in BLOCKS.items()}
        for name in METHODS:
            z, _ = design(name, geo, x)
            self.assertEqual(z.shape[:2], size)
            self.assertTrue(np.isfinite(z).all())
        g, _ = design('G', geo, x)
        h, d = design('G_H', geo, x)
        self.assertEqual(d, 432)
        np.testing.assert_array_equal(g, h[..., :-d])
        np.testing.assert_array_equal(h[..., -d:], x['H'])
        self.assertEqual(design('G_static_H', geo, x)[1], 48)
        np.testing.assert_array_equal(design('G_support', geo, x)[0][..., g.shape[-1]:],
                                      x['H'][..., ::2])

    def test_permute_only_hidden(self):
        scores = np.arange(3*34).reshape(3, 34).astype(float)
        a = np.full_like(scores, 7.)
        h = dict(absolute=scores, absolute_content=scores-a, absolute_shift=a)
        data = dict(P=dict(absolute=a), L=dict(absolute=a), G_H=h)
        result = align(data, scores[None].astype(int), 'absolute')
        np.testing.assert_array_equal(np.roll(scores, 1, axis=0), result['exchange1'][0])

    def test_relative(self):
        y = np.zeros((22, 3, 34), np.int8)
        y[:, 0, 2] = 1
        g = np.ones_like(y, dtype=bool)
        base = np.arange(34.)+np.arange(3.)[None, :, None]+np.zeros(y.shape)
        report, _ = differences(dict(absolute_prior=base, exact=base+y), y, g, list(range(22)))
        self.assertEqual(report['absolute_prior']['tied'], 22*2*8)
        self.assertEqual(report['exact']['mse'], 0.)

    def test_no_change_is_not_zero_interaction(self):
        from experiments.E4_67C11_value.risk_eval import absolute_details
        y = np.zeros((1, 3, 34), np.int8)
        y[:, 0, 2:4] = 1
        a = absolute_details(y.astype(float), y, np.ones_like(y, bool), ['test'])
        self.assertEqual(a['drift']['changed']['n'], 4)
        self.assertEqual(a['drift']['unchanged']['n'], 3*33-4)
        self.assertEqual(a['constant_rectangles'], 3*(36*3+15)-2*(36-21))
