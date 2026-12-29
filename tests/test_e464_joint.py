import unittest
import numpy as np

from experiments.E4_64_joint.head import choose, features, design, fit, predict
from experiments.E4_64_joint.measure import score


class Paired(unittest.TestCase):
    def test_direction_swap(self):
        x = np.arange(168.).reshape(4, 2, 3, 7)
        for k, a in features(x).items():
            np.testing.assert_array_equal(features(x[:, ::-1])[k], a[:, ::-1])

    def test_no_longer_prefix(self):
        x = np.arange(168.).reshape(4, 2, 3, 7)
        y = x.copy()
        y[:, :, 2] += 100
        np.testing.assert_array_equal(design(y)[:, :, :2], design(x)[:, :, :2])

    def test_pair_loss(self):
        x = np.arange(24.).reshape(4, 2, 3, 1)
        z = design(x)
        y = x[..., 0] % 2 == 0
        m = fit(z, y)
        np.testing.assert_allclose(predict(m, z[:, ::-1]), predict(m, z)[:, ::-1])
        with self.assertRaises(ValueError):
            fit(z, np.ones_like(y))

    def test_priority_and_empty(self):
        p = np.zeros((3, 2, 3))
        ok = np.ones_like(p, bool)
        ok[1] = False
        flag = np.zeros_like(ok)
        flag[0, 1, 0] = True
        p[0, 0, 2] = 1.
        np.testing.assert_array_equal(choose(ok, flag, p), [3, -1, 2])
        p[1] = np.nan
        with self.assertRaises(ValueError):
            choose(ok, flag, p)

    def test_strict_ties(self):
        truth = np.array([[["FREE", "CONTACT", "PENETRATION"], ["PENETRATION"]*3]])
        a = score(np.full((1, 2, 3), .5), truth)
        self.assertEqual(a["all"], dict(total=2, win=0, tie=2, correct=0))
        self.assertEqual(a["false_contact"], 1)
