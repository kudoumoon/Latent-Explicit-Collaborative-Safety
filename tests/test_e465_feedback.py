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
