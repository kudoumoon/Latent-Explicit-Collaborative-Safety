import unittest

import numpy as np

from experiments.E4_67C17_intent import feedback as f, evaluate as e


class PhysicalFeedbackTest(unittest.TestCase):
    def test_single_prefix(self):
        rng = np.random.default_rng(91)
        shape = (24, 2, 9, 3)
        inputs = [rng.normal(size=shape), rng.integers(0, 6, size=shape),
                  rng.integers(0, 2, size=shape)]
        h = rng.normal(size=shape[:-1])
        x = f.features(*inputs, h)
        labels = rng.random(shape) > .91
        states = (f.fit(x[0], labels.any(-2)), f.fit(x[1], labels))
        r, a = f.read(states, x)
        self.assertTrue((np.diff(r) >= 0).all() and (np.diff(a) >= 0).all())
        for z in (1, 2):
            subset = f.features(*(t[..., :z] for t in inputs), h)
            sub = f.read(states, subset)
            for j, out in enumerate((r, a)):
                np.testing.assert_allclose(out[..., :z], sub[j], rtol=1e-12)
        h[:, 0] = 0.
        other = f.read(states, f.features(*inputs, h))
        for j, out in enumerate((r, a)):
            np.testing.assert_array_equal(out[:, 1], other[j][:, 1])

    def test_no_implicit_veto(self):
        base = np.array(['PASS', 'PASS', 'UNKNOWN', 'REJECT'])
        hit = np.ones(4, bool)
        for mask in [np.zeros(4, bool), hit]:
            actual = f.certify(base, mask, hit, ~mask)
            np.testing.assert_array_equal(base, actual)
        np.testing.assert_array_equal(f.certify(base, hit, ~hit, hit), base)
        self.assertEqual(f.certify(base, hit, hit, hit)[0], 'REJECT')

    def test_two_entrances(self):
        old = np.zeros((9, 3), int)
        old[4, 0] = 2
        risk = np.array([.01, .52, .99])
        score = np.zeros_like(old, dtype=float)
        score[7, :] = .7
        s = f.nominate(risk, score, old, np.array(['PASS', 'PASS', 'REJECT']))
        self.assertEqual(s['request'].tolist(), [True, True, False])
        self.assertEqual(s['rank'].tolist(), [7, 7, 7])
        with self.assertRaises(ValueError):
            f.nominate(risk*np.nan, score, old, np.array(['PASS']*3))

    def test_budget_symmetry(self):
        priority = np.array([1., 2., 1.])
        fixed = np.array([2, 1, 0])
        np.testing.assert_allclose(e.curve(priority, fixed), [0, 1, 2, 3])
        np.testing.assert_allclose(e.curve(priority, fixed[::-1]), [0, 1, 2, 3])

    def test_no_training_data(self):
        with self.assertRaises(ValueError):
            f.fit(np.ones((3, 2)), np.zeros(3, bool))

    def test_locked_length_baseline(self):
        y = np.zeros((24, 7, 2, 3), bool)
        y[:, 1, 1, 2] = y[:, 2, 0, 2] = True
        y[:, 5, 0, 1] = y[:, 6, 1, 1] = True
        y = y.reshape(168, 2, 3)
        for risk, expected in [(y.astype(float), 24), (np.broadcast_to(f.LENGTH, y.shape), 0)]:
            self.assertEqual(e.pairs(risk, y)['reversal']['remove']['full'], expected)
