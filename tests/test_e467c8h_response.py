import json
import unittest

import numpy as np

from experiments.E4_67C8H_validity import response as h


class TestResponse(unittest.TestCase):
    def test_signed_channels_and_variable_block_sizes(self):
        rgb = np.zeros((2, 480, 832, 3), dtype=np.uint8)
        rgb[0, 0, 0] = [255, 0, 9]
        rgb[1, 0, 0] = [0, 7, 9]
        d = np.zeros((2, 60, 80))
        d[1, 0, :] = 3
        loc = np.array([0, 6])
        channels = h.cheap_inputs(rgb, d, loc)
        np.testing.assert_array_equal(channels['RGB'][0, :3], [-255, 7, 0])
        np.testing.assert_array_equal(channels['RGB_stat'][0]*1024,
                                      [0, 7, 0, 255, 0, 0, 0, 1, 0, 1, 0, 0])
        self.assertEqual(sorted(map(len, h.tiles(d[0], loc))), [12, 16])
        np.testing.assert_array_equal(channels['depth'], [[.75, 0, .25, 0]]*2)
        with self.assertRaises(ValueError):
            h.cheap_inputs(rgb, d, np.array([0, 0]))

    def test_local_and_other(self):
        a = np.zeros((2, 3, 2))
        a[1, 2] = [3, -4]
        x = h.hidden_inputs(a, np.array([0, 2]), np.eye(2))
        np.testing.assert_array_equal(x['H_norm_sq'], [[0, 0], [5, 25]])
        np.testing.assert_array_equal(x['H_unit'], [[0, 0], [.6, -.8]])
        np.testing.assert_array_equal(x['H_other'], [[3, -4], [0, 0]])
        np.testing.assert_array_equal(x['H_global'][0], x['H_global'][1])
        np.testing.assert_array_equal(x['C4_proj'], x['H_delta'])

    def test_weighted_dual_matches_independent_primal(self):
        rng = np.random.default_rng(77)
        y = np.array([0]*9+[1]*3+[2]*2)
        names = h.COMBINED['cheap_H']+('H_other',)
        a = {k: rng.normal(size=(len(y), i+1)) for i, k in enumerate(names)}
        b = {k: rng.normal(size=(11, i+1)) for i, k in enumerate(names)}
        w = 1/(3*np.bincount(y)[y])
        pred, params = h.readout(a, b, y)
        z = []
        for k in names[:3]:
            v = np.vstack((a[k], b[k]))-np.average(a[k], axis=0, weights=w)
            v /= np.sqrt(3*np.sum(v[:len(y)]**2*w[:, None]))
            z.append(v)
        x = np.column_stack([np.ones(25), *z])
        train = x[:len(y)]
        reg = np.diag([0]+[h.RIDGE]*(x.shape[1]-1))
        coeff = np.linalg.solve(train.T @ (w[:, None]*train)+reg, train.T @ (w[:, None]*np.eye(3)[y]))
        np.testing.assert_allclose(x[len(y):] @ coeff, pred['cheap_H'], atol=1e-12)
        _, other = h.readout(a, {k: v*1e5 for k, v in b.items()}, y)
        for k in params:
            np.testing.assert_array_equal(params[k], other[k])

    def test_folds_scoring_and_three_class_transfer(self):
        def layout(c5):
            states = h.EVENTS if c5 else h.STATES
            rows = [dict(group=g, **{'event' if c5 else 'state': state})
                    for g in range(24 if c5 else 18) for state in states]
            ids = [dict(group=r['group'], i=i, side=s)
                   for i, r in enumerate(rows) for s in range(2)]
            return ids, h.labels(rows, c5)

        ids5, y5 = layout(True)
        ids4, y4 = layout(False)
        rng = np.random.default_rng(45)
        keys = ('RGB_stat', 'depth', 'H_delta', 'H_other')
        a = {k: rng.normal(size=(336, 3)) for k in keys+h.EXTRA}
        b = {k: rng.normal(size=(180, 3)) for k in keys}
        p, par = h.predict(a, b, ids5, np.array([r['target'] for r in y5]))
        for fold in range(6):
            t = par[f'C5_{fold}_fit']
            v = par[f'C5_{fold}_valid']
            self.assertFalse(np.any(t//56 == fold))
            self.assertTrue(np.all(v//56 == fold))
        self.assertNotIn('VAE', p['C4'][0])
        self.assertIn('VAE', p['C5'][0])
        for c5, ids, labels in [(True, ids5, y5), (False, ids4, y4)]:
            rows = [dict(**u, **t, scores=v) for u, t, v in
                    zip(ids, labels, p['C5' if c5 else 'C4'], strict=True)]
            report = h.evaluate(rows, c5)
            json.dumps(report, allow_nan=False)
            if c5:
                self.assertEqual(report['omit'][3]['methods']['H_delta']['n'], 280)
            else:
                self.assertIsNone(report['all']['methods']['H_delta']['recall'][2])
        y = np.array([1, 0, 0, 0])
        color = np.array([0, 0, 1, 0], dtype=bool)
        k = h.metrics(y, color, np.array([[0., 0., 0.]]*2+[[0., 0., 1.]]*2))
        self.assertEqual(k['pair']['rate'], .5)
        self.assertEqual(k['color_fp'], 1)
        self.assertEqual(k['move_fp'], 2)
        self.assertEqual(k['confusion'], [[1, 0, 2], [1, 0, 0], [0, 0, 0]])
        self.assertAlmostEqual(k['macro'], 1/6)
