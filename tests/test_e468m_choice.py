import unittest
import numpy as np

from experiments.E4_68M_relations import choice as ch


class TestChoice(unittest.TestCase):
    def test_boundary(self):
        z = np.full((4, 4), 2.)
        z[0, 0] = 1.
        p = np.array([[18., 18., 1.], [18.01, 18.01, 1.], [6., 6., 1.]])
        np.testing.assert_array_equal(ch.robust(p, np.eye(3), z), [True, False, True])
        self.assertFalse(any(np.any(a[:2]) for a in ch.alt.check_middle(p, np.eye(3), z)))

    def test_legal_addresses(self):
        x = ch.conditional(np.array([[7, 4, -1]]), np.array([[0., np.log(3.), -np.inf]]),
                           np.array([[4, 7, 2, 3]]))
        np.testing.assert_allclose(x, [[.75, .25, 0., 0.]])
        with self.assertRaises(ValueError):
            ch.conditional(np.array([[-1]]), np.array([[0.]]), np.array([[3]]))

    def test_pair(self):
        w = np.array([[[0., 0., .75, .25], [.5, .25, .125, .125]]])
        val, which = ch.methods(dict.fromkeys(ch.tr.rf.ARMS, w), np.arange(16)[None] == 8)
        self.assertEqual(which['hy'][0], 8)
        self.assertEqual(which['rotate'][0], 13)
        self.assertEqual(val['hy'][0], 1.)
        self.assertAlmostEqual(val['mass'][0], .375)

    def test_other_sources_and_commands(self):
        key = (np.array([0]), np.array([1]), np.array([0]))
        out = ch.aggregate(np.array([[.94, .94]]), np.array([[.9, .8]]),
                           np.ones((1, 2, 2), bool), key, np.array([0.]),
                           np.array([1.]), np.array([0.]))
        self.assertEqual(out[0, 0], .94)
        self.assertAlmostEqual(out[0, 1], ch.expit(.8))
