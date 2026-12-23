import unittest
import numpy as np
from experiments.E4_65_feedback.rank import design, mass, predict, train


class TestOffset(unittest.TestCase):
    def test_feedback_budget(self):
        y = np.array([1, 1, 0, 0], bool)
        passed = np.array([1, 0, 1, 0], bool)
        a, b = [mass(y, passed, k) for k in ("positive", "feedback")]
        self.assertAlmostEqual(a[y].sum(), b[y].sum())
        self.assertGreater(b[0], a[0])
        self.assertEqual(a[2], b[2])

    def test_swap_and_order(self):
        data = np.random.default_rng(65).normal(size=(60, 2, 3, 5))
        x = design(data, "uniform")
        y = data[..., 0] > 0.
        p = train(x, y, ~y, "uniform")
        a = predict(x, p)
        np.testing.assert_allclose(predict(design(data[:, ::-1], "uniform"), p), a[:, ::-1])
        np.testing.assert_array_equal(a[:, 0] > a[:, 1],
                                      (data[:, 0, :, 0] > data[:, 1, :, 0]))

    def test_missing_failures(self):
        with self.assertRaises(ValueError):
            mass(np.array([True]), np.array([False]), "feedback")


class TestSampling(unittest.TestCase):
    def test_edges(self):
        from experiments.E4_65_feedback.memory import narrow
        def line(x):
            return np.array(x)[:, None]
        self.assertIsNone(narrow(line([2, 1, 1])))
        self.assertEqual(narrow(line([2, 1, 1, 3, 2])), 3)
        self.assertEqual(narrow(line([3, 2, 3, 2, 3])), 1)

    def test_pixel_ray(self):
        from experiments.E4_65_feedback.memory import point, F
        p = point(np.eye(4), 415, 2.)
        np.testing.assert_allclose(p, [-1./F, 1./F, -2.])

    def test_removal(self):
        from experiments.E4_65_feedback.memory import scene, changed, routes, removed_free
        for view in ("turn", "occlusion"):
            w = changed(scene.make((.32, .72), view=view))
            paths = routes(w.axes)
            removed_free(w, paths, view == "occlusion")
            with self.assertRaises(ValueError):
                removed_free(w, paths, view != "occlusion")
            paths[0][1, 0] = 3.
            with self.assertRaises(ValueError):
                removed_free(w, paths, view == "occlusion")

    def test_no_retroactive_mixing(self):
        from experiments.E4_65_feedback.memory import TEMP, ENTRY
        from experiments.E4_65_feedback.combine import options, select
        bank = np.zeros(TEMP+26, dtype=ENTRY)
        bank["valid"][TEMP:] = 1
        sets = options(bank, 1)
        self.assertFalse((sets["fixed"] & sets["edge"]).any())
        d = np.ones((len(bank), 6))
        d[0, 0], d[-1, 1] = 0., 0.
        scores = np.ones((6, 2))
        scores[1, 1] = 2.
        rows = [r for r in select(bank, 1, d, np.ones(6, bool), scores)
                if r[:2] == ["merged", "late"]]
        self.assertEqual([r[-1] for r in rows], [1, 2])
        self.assertEqual([r[4] for r in rows], [1, 1])
