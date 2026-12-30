"""Analytic G9 support bounds use no fitted knobs or hidden replies."""
from itertools import combinations
import unittest

import numpy as np

from experiments.E4_68G_relations.surface_limit import bounds, counts, sigmoid


class Reach(unittest.TestCase):
    def test_extreme_cases_and_relaxation(self):
        weight = np.array([[[.1, .85, .07, .1], [.3, .6, .88, .51]]])
        valid = np.ones((1, 4), bool)
        start = np.array([[.01, .22, .05, .01]])
        offset = np.array([[-.7, 1.]])
        intervals = []
        for a, b in combinations(range(4), 2):
            ids = np.array([[a, b]])
            actual = bounds(weight, start, valid, offset, ids, count=2)
            for i, value in ((0, start[0, [a, b]]), (2, 1.)):
                copy = weight.copy()
                copy[:, :, [a, b]] = value
                expected = sigmoid(offset+np.log(copy.sum(2)))
                np.testing.assert_allclose(expected, actual[i])
            intervals.append(actual)
        any_two = bounds(weight, start, valid, offset, count=2)
        np.testing.assert_allclose(any_two[0], np.min(intervals, axis=0)[0])
        np.testing.assert_allclose(any_two[2], np.max(intervals, axis=0)[2])

    def test_missing_destination_cannot_change_anything(self):
        fixed = np.array([[True, False, True]])
        w = np.array([[[.4, 1., .1]]])
        interval = bounds(w, np.zeros((1, 3)), fixed, np.zeros((1, 1)), np.array([[1]]), count=1)
        np.testing.assert_allclose(interval, 1./3.)
        with self.assertRaises(ValueError):
            bounds(w, np.ones((1, 3)), fixed, np.zeros((1, 1)), count=1)

    def test_ambiguity_counts_conservatively(self):
        table = np.array([[.2, .4, .6, .5], [.3, .45, .7, .9], [.4, .5-1.e-6, .8, .99]])
        report = counts(table, table[1], np.array([True, True, False, False]),
                        np.array([False, False, False, True]), 1.e-5)
        self.assertEqual(report['could_recover'], 1)
        self.assertEqual(report['near'], 2)
        self.assertEqual(report['contact_could_clear'], 1)
        self.assertEqual(report['unreachable_false'], 1)
        self.assertEqual(report['possible_changes'], 2)
