import unittest

import numpy as np

from experiments.E4_68M_relations import site_edit as se


class SiteEdit(unittest.TestCase):
    def test_all_replacements_including_ties(self):
        row = np.array([[[2, 2, 1], [3, 2, 1]]])
        other = np.array([[[1, 1, 3], [1, 1, 1]]])
        got = se.replace_one(row, other)
        for i in range(3):
            ref = row.copy()
            ref[..., i] = other[..., i]
            np.testing.assert_array_equal(got[..., i], ref.max(-1))

    def test_conditional_excludes_active_when_fixed(self):
        laws = {k:dict(weight=np.array([[1.], [999.]]), bias=np.array([k, -10.]))
                for k in (0, 1)}
        pred = se.risk(np.array([[[0., -2]], [[-1., -3]]]), np.zeros((2, 1)), [0, 1], laws)
        np.testing.assert_allclose(pred[:, 0], [[.75, .5+.5/(1+np.exp(2))]]*2)

    def test_bound_both_sides_and_unresolved(self):
        pts = np.array([[0., 0., 0.], [1., 0., 0.]])
        centres = np.array([[.01, 0., 0.], [.4, 0., 0.], [.95, 0., 0.]])
        low, high = se.bounds(centres, pts, np.array([[-.1], [.4]]), np.array([[-.09], [.41]]))
        np.testing.assert_allclose(low[:, 0], [-.11, -.2, .35])
        np.testing.assert_allclose(high[:, 0], [-.08, .31, .46])

    def test_substitutes_contribute_without_being_necessary(self):
        p = dict(full=np.array([[.7]]), same=np.array([[.4]]),
                 add=np.array([[[.6, .7]]]), remove=np.array([[[.7, .6]]]))
        counts, cases = se.effects(p, {}, np.array([[2]]), [0])
        self.assertEqual(counts['add']['multiple'], 1)
        self.assertEqual(counts['remove']['none'], 1)
        self.assertEqual(len(cases[0]['sites']), 2)
