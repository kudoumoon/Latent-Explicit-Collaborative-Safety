import unittest

import numpy as np

from experiments.E4_68M_relations import source_game as g


class SourceGameTest(unittest.TestCase):
    def test_nonmonotone(self):
        val = g.BITS[:, 0] * (1-g.BITS[:, 1])
        np.testing.assert_allclose(g.decompose(val), [.5, -.5, 0., 0.])

    def test_mask(self):
        for n in range(4):
            p = np.arange(4) < n
            q = ~p & (np.arange(4) < 3)
            m = g.masks(np.array([p, q]), 2)
            self.assertTrue((m.sum(1) == 1).all())
            self.assertTrue((m[:, 0].sum(1) == n).all())
            np.testing.assert_array_equal(m, g.masks(np.array([p, q]), 2))

    def game(self, bits, face=(False, False)):
        return g.evaluate(g.masks(np.eye(3, dtype=bool)[:2], 7), np.array(bits, bool),
                          np.ones((2, 3, 3)), np.array([[2., -1.]]*3),
                          np.zeros(2, np.float32), np.array(face))

    def test_same_support_is_necessary_but_does_not_distinguish(self):
        game = self.game([[1, 0, 0], [1, 0, 0]])
        self.assertTrue(game['alarm'][0].all())
        self.assertFalse(game['flags'][0, 0])
        self.assertEqual(game['phi'][0, 0], 0.)

    def test_face_protects_without_score_change(self):
        game = self.game([[0, 0, 0], [1, 0, 0]], (False, True))
        self.assertTrue(game['flags'][0].all())
        np.testing.assert_allclose(game['phi'][0], [.5, 0., 0., .5])
        self.assertEqual(game['psi'][0, -1], 0.)

    def test_redundancy(self):
        game = self.game([[0, 0, 0], [1, 1, 0]])
        np.testing.assert_array_equal(game['flags'][0], [True, True, False])
        np.testing.assert_allclose(game['phi'][0], [.5, .5, 0., 0.])
