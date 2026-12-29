"""Synthetic invariants. No experimental data read."""
import unittest

import numpy as np
from experiments.E4_67C9_motion.design import actions, cross, predict, scale
from experiments.E4_67C9_motion.prepare import canon
from experiments.E4_67C9_motion.score import absolute, paired


class MotionReadout(unittest.TestCase):
    def test_sorting(self):
        a = np.random.default_rng(14).normal(size=(34, 3))
        np.testing.assert_array_equal(a[canon(a)], a[::-1][canon(a[::-1])])
        a[0] = a[1]
        with self.assertRaises(ValueError):
            canon(a)

    def test_no_dev_fit_or_rank_selection(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(16, 57))
        gate = rng.normal(size=(16, 5, 4))
        z, _ = cross(x, gate, 9)
        full = (gate[..., None]*scale(x, 9)[:, None, None]).reshape(80, -1)
        small = z.reshape(80, -1)
        np.testing.assert_allclose(full @ full[:45].T, small @ small[:45].T, atol=1e-10)
        x[10:] += 99
        np.testing.assert_array_equal(z[:9], cross(x, gate, 9)[0][:9])

    def test_candidate_independence(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(10, 11, 3))
        a[:, 0] = 0
        self.assertTrue(np.isfinite(actions(a)[0]).all())
        x = {k: rng.normal(size=(10, 11, 3)) for k in ('last', 'local', 'recent', 'wrong')}
        x.update(actions=a, velocity=a[:, :, 0], accel=a[:, :, 2])
        x['global'] = np.log1p(rng.uniform(size=(10, 200)))
        y = rng.integers(0, 2, size=(7, 11))
        y[:, 0] = -1
        def run():
            return {k: v for _, d, _ in predict(x, y, 'A', {}) for k, v in d.items()}
        scores = run()
        for name in x:
            if name != 'global':
                x[name] = x[name].copy()
                x[name][7:] = x[name][7:, ::-1]
        for name, v in run().items():
            np.testing.assert_allclose(v, scores[name][:, ::-1], atol=1e-10)

    def test_absolute_and_unknown(self):
        z = np.array([[[np.nan, -1., 0., .5, .2]]])
        y = np.array([[[1, 1, 0, 2, 1]]])
        g = np.array([[[True, True, True, True, False]]])
        r = absolute(z, y, g, True)
        self.assertEqual(r['dynamic']['unknown'], 1)
        self.assertEqual(r['free']['quiet'], 1)
        self.assertEqual(r['navigation']['alarm'], 1)
        self.assertEqual(r['stop_block']['quiet'], 1)
        self.assertEqual(r['contact']['alarm'], 1)

    def test_paired_intervals(self):
        def rows(v):
            return {'main': {'by_scene': [dict(scene=i, primary=v, four_correct=v)
                                          for i in range(20)]}}
        s = paired(rows(.75), rows(.5))
        self.assertEqual(s['primary']['leave'], [.25, .25])
        self.assertEqual(s['four_correct']['ci'], [.25, .25])
