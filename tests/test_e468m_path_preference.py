import unittest

import numpy as np

from experiments.E4_68M_relations import path_preference as pp


class PathTests(unittest.TestCase):
    def test_conflict_and_unknown(self):
        x = np.array([[[1, 1, 1, 0], [0, 0, 0, 1]]*2], bool)
        a, b, err = pp.counts(x, np.array([[0, 1, 2, 3]]))
        self.assertEqual((a[0, 0], b[0, 0]), (1, 1))
        self.assertTrue((err == 1).all())

    def test_history_weights(self):
        a = np.array([[2, 0], [1, 3], [0, 1]])
        _, _, w, target = pp.examples(np.array([1, 2, 2]), a, a)
        np.testing.assert_allclose(w, [.5, .0625, .1875, .25])
        np.testing.assert_allclose(target, .5)

    def test_preference(self):
        hits = np.array([[[True], [False], [False], [False]]]*2)
        a, b, _ = pp.counts(hits, np.zeros((2, 1), int))
        _, _, w, _ = pp.fit(np.empty((2, 0)), np.arange(2), a, b)
        self.assertEqual(pp.choose(w.T)[0], 0)
        self.assertEqual(pp.choose(np.array([[0., 1., 1., 0.]]))[0], 0)

    def test_refusal(self):
        gated, raw = pp.remove(np.array([1, 0]), np.array([0, 0, 1]),
                               np.array([[0, 0, 0], [1, 0, 0]], bool),
                               np.array([[1, 1, 1], [0, 0, 0]], bool))
        np.testing.assert_array_equal(gated, [1, 0, 0])
        np.testing.assert_array_equal(raw, [1, 1, 0])

    def test_clock(self):
        r = np.zeros((2, 4, 2, 18), int)
        r[0, 0, 0, :4] = 1
        f = pp.describe(r, np.zeros((3, 2, 3)), np.zeros((3, 2)),
                        np.zeros((2, 2, 3)), np.ones((2, 2, 3)))
        self.assertEqual(pp.features('full', *f).sum(), 1.)
        self.assertEqual(pp.features('clock', *f).sum(), 0.)
        self.assertEqual(pp.features('shift', *f).sum(), 13.)
