"""Intervention identity and 132+12 readout checks without real trials."""
import unittest

import numpy as np

from experiments.E4_67C11_value.physical_value import fixed, collect, choose, Reader, COUNT
from experiments.E4_67C11_value.value_predict import replay, logit
from experiments.E4_67C11_value.value_score import use_report


class CrossedValue(unittest.TestCase):
    def test_donor_rows(self):
        rng = np.random.default_rng(42)
        rows = []
        for p in (.05, .10, .15):
            hit = rng.random((34, COUNT, 9)) < p
            rows.append(dict(hit=np.packbits(hit, axis=0),
                             supported=np.packbits(hit & (rng.random(hit.shape) < .1), axis=0),
                             state=rng.integers(0, 7, (COUNT, 9))))
        perms = np.array([[2, 0, 1], [1, 2, 0]])
        now = np.tile(rng.normal(size=(34, 32)), (3, 1, 1))
        plans = dict(fixed=np.stack([fixed()]*3), H=np.stack([
            choose(rng.normal(size=(12, 1560))) for _ in range(3)]))
        net = Reader(rng.normal(size=53)*.02, -1.)
        s, v = replay(net, now, plans, perms, rows.__getitem__)
        self.assertTrue(np.allclose(s['H']-s['remove'], v['H'][..., 1], atol=1e-13))
        np.testing.assert_allclose(s['H']-s['fixed'], v['H'][..., 3]-v['H'][..., 5], atol=1e-13)
        np.testing.assert_allclose(s['H']-s['fixed'], v['H'][..., 9:].sum(-1), atol=1e-13)
        self.assertFalse(v['fixed'][..., 8].any())
        for tag, order in enumerate(perms, 1):
            for i, j in enumerate(order):
                for mode, k, h in [('s', i, j), ('d', j, i), ('b', j, j)]:
                    expected = logit(net, now[i], collect(rows[k], plans['H'][h]))
                    np.testing.assert_array_equal(s[f'{mode}{tag}__H'][i], expected)
            np.testing.assert_array_equal(s[f's{tag}__fixed'], s['fixed'])
        with self.assertRaises(ValueError):
            now[0, 0, 0] += .1
            replay(net, now, plans, perms, rows.__getitem__)

    def test_decomposed_effect(self):
        y = np.zeros((2, 3, 34), dtype=int)
        y[:, 0, 3] = 1
        y[:, 1, 3] = 2
        z = np.zeros_like(y, dtype=float)
        z[:, :, 3] = .1
        x = np.stack((z != 0., z, z != 0., z, z*0, z*0, z*0, z*0, z*0+1), -1)
        x = np.concatenate([x, z[..., None], np.zeros((*z.shape, 11))], -1)
        result = use_report(x, z, z*0., y, np.ones_like(y, bool), z*0)
        self.assertEqual(result['brier_nonadditivity'], 0.)
        self.assertEqual(result['dynamic']['improved'], 2)
        self.assertEqual(result['free']['harmed'], 2)
        self.assertEqual(result['contact']['active'], 2)
        with self.assertRaises(ValueError):
            use_report(x, z, z, y, np.ones_like(y, bool), z*0)
