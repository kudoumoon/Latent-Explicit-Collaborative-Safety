import unittest

import numpy as np

from experiments.E4_68M_relations import group_model as gm, group_fit as gf


class Groups(unittest.TestCase):
    def test_no_wrap_or_diagonal(self):
        xyz = np.zeros((6, 3))
        loc = [s.tolist() for s, _ in gm.groups(np.array([0, 0, 1, 1, 1, 0], bool), xyz, 3)]
        self.assertEqual(loc, [[2], [3, 4]])

    def test_depth_edges(self):
        xyz = np.zeros((6, 3))
        xyz[1] = .3
        parts = list(gm.groups(np.ones(6, bool), xyz, 3))
        self.assertEqual([s.tolist() for s, _ in parts], [[0, 2, 3, 4, 5], [1]])
        self.assertEqual(len(parts[0][1]), 4)

    def test_no_evidence_and_interval(self):
        ix = np.array([True, True])
        low = np.array([-.001, -.002])
        high = np.array([.001, -.001])
        self.assertEqual(gm.target(ix, low, high), -1)
        self.assertEqual(gm.target(~ix, low, high), 0)
        self.assertEqual(gm.target(ix, high, high), 0)
        self.assertEqual(gm.target(ix, low, low), 1)

    def test_invariance_and_reversal(self):
        xyz = np.array([[0., 0, 1], [.04, 0, 1], [.1, 0, 1]])
        part, edge = next(gm.groups(np.ones(3, bool), xyz, 3))
        delta = np.ones((3, 3, 3))
        value = gm.relation(xyz, delta, edge)
        np.testing.assert_allclose(value, [1, 0, 0, 0, 0, 0, 0])
        delta[0, 0, 0] = .95
        # Collinear edge reversal can leave both averaged norms unchanged.
        np.testing.assert_allclose(gm.relation(xyz, delta, edge),
                                   gm.relation(xyz, delta[:, ::-1], edge))
        delta[0, 0, 1] = .95
        x = gm.features(part, edge, xyz, np.ones(3), np.arange(3), delta, np.ones((3, 3)),
                        np.ones((2, 3, 3)), np.zeros((2, 3, 3)))[None]
        self.assertFalse(np.allclose(gm.select(x, 'reversed'), gm.select(x, 'relation')))
        np.testing.assert_array_equal(gm.select(x, 'wrong')[:, :19], gm.select(x, 'relation'))
        for mode in gm.BLOCKS:
            self.assertEqual(gm.select(x, mode).shape, (1, gm.BLOCKS[mode]))

    def test_absent_and_ties(self):
        p = np.array([.3, .4, .4])
        peak, first = gm.collapse(p, np.zeros(3, int), np.array([1, 0, 0]), 2)
        self.assertEqual((peak[0, 0], first[0, 0]), (.4, 1))
        self.assertEqual((peak[1, 0], first[1, 0]), (0., -1))

    def test_equal_weight_and_constant_input(self):
        history = np.array([0, 0, 1])
        np.testing.assert_array_equal(gm.mass(history), [.25, .25, .5])
        theta, _ = gm.fit(np.array([[1., 0], [1., 0], [1., 1]]), np.array([0, 0, 1]), history)
        self.assertTrue(theta[1] == 0 < theta[2])

    def test_reject_out_of_fold_extended_labels(self):
        with self.assertRaisesRegex(ValueError, 'outside training domain'):
            gf.train('hy', np.array([[40, 1, 0, 0, 1]]), np.zeros((1, 38)), [np.array([0])],
                     None, dict(fold=np.zeros(162, int)))
