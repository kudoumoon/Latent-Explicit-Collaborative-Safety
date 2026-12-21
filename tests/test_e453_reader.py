import unittest

import numpy as np

from experiments.E4_53_segment import kernel, reader, scene


class ReaderTests(unittest.TestCase):
    def test_survival_and_risk_set(self):
        h = np.array([[0., .5, .5], [1., .4, .3]])
        risk, event = kernel.hazards(h)
        np.testing.assert_allclose(event, [[0., .5, .25, .25], [1., 0., 0., 0.]])
        np.testing.assert_allclose(risk, [[0., .5, .75], [1., 1., 1.]])
        ix, y = reader.fit_indices(np.array([0, 1, 2, 3]), np.arange(4), 3)
        np.testing.assert_array_equal(ix, [0, 3, 4, 6, 7, 8, 9, 10, 11])
        np.testing.assert_array_equal(y, [1, 0, 1, 0, 0, 1, 0, 0, 0])

    def test_normalization_uses_training_rows_only(self):
        x = np.arange(18.).reshape(6, 3)
        train = np.array([0, 2, 3, 4])
        raw = kernel.normalized(x @ x.T, train)
        z = x - x[train].mean(0)
        np.testing.assert_allclose(raw, z @ z.T/(z[train]**2).sum(1).mean())
        x[-1] = 800.
        changed = kernel.normalized(x @ x.T, train)
        np.testing.assert_allclose(kernel.kernel(raw, train)[train], kernel.kernel(changed, train)[train])

    def test_optimizer_and_ties(self):
        x = np.array([[-1., 0.], [1., 0.], [1., 0.], [-1., 0.]])
        train = np.arange(4)
        k = kernel.kernel(kernel.normalized(x@x.T, train), train)
        y = np.array([0, 1, 1, 0])
        alpha, info = kernel.fit(k, y)
        self.assertEqual(info["status"], 0)
        score = kernel.predict(k, alpha)
        self.assertEqual(score[1], score[2])
        self.assertEqual(score[0], score[3])
        self.assertGreater(score[1], score[0])
        np.testing.assert_allclose(alpha, y - score, atol=1e-5)

    def test_window_controls(self):
        rows = [dict(layout=i, variant=s) for i in [12, 13] for s in scene.STATES]
        mapping = dict(reader.views(rows, 3))
        paths = np.arange(108)
        np.testing.assert_equal(mapping.pop("swap").reshape(-1, 2, 3),
                                paths.reshape(-1, 2, 3)[:, ::-1])
        for ix in paths:
            other = {a[ix] for a in mapping.values()}
            self.assertEqual(len(other), 8)
            self.assertNotIn(ix, other)
            self.assertTrue(all(t % 6 == ix % 6 and t // 54 == ix // 54 for t in other))

    def test_splits_are_disjoint(self):
        for layout in scene.LAYOUTS["main"]:
            phases = [reader.role(dict(layout=layout), fold, {}) for fold in range(6)]
            self.assertEqual(sorted(phases), ["test", "train", "train", "train", "train", "val"])
