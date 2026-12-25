import unittest

import numpy as np

from experiments.E4_67C7E_query.labels import classify, probes
from experiments.E4_67C7E_query.predict import field, layout, probabilities


class PhysicalReturn(unittest.TestCase):
    def test_precedence_and_ambiguity(self):
        result = classify(np.array([True]+[False]*7), np.array([1]*4+[2]*3+[0]),
                          np.array([1, 1, 0, 0, 1, 0, 0, 0]),
                          np.array([0, 0, 1, 0, 1, 1, 0, 0]),
                          np.array([0, 0, 0, 1, 0, 1, 0, 0]))
        np.testing.assert_array_equal(result, [0, 1, 2, 2, 3, 2, 3, 3])

    def test_invalid_partition(self):
        with self.assertRaises(ValueError):
            classify(np.array([False]), *[np.ones(1)]*4)

    def test_integer_probe_depth(self):
        k = np.array([[512., 0, 416], [0, 512, 240], [0, 0, 1.]])
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        moves = np.array([[0, .6], [0, 0]])
        for depth, target in ((5., 1), (.01, 2), (0., 3)):
            counts = probes(k, pose, moves, np.full((480, 832), depth))
            self.assertGreater(counts[0, 0].sum(), 0)
            self.assertEqual(counts[:, 1].sum(), 0)
            np.testing.assert_array_equal(counts[0], counts[target])

    def test_query_support(self):
        bins = np.zeros((3, 4, 8))
        bins[2, 3, 1:3] = [1, 3]
        a, j, q, f = layout(bins, np.ones((3, 4)))
        self.assertEqual((a.item(), j.item()), (2, 3))
        np.testing.assert_allclose(q[0, 1:3], [.25, .75])
        self.assertAlmostEqual(f[0, -1], np.log(4/320))

    def test_probability(self):
        for c in (2, 4):
            p = dict(G=np.zeros((3, 8*c)), cmd=np.zeros((5, c)))
            p['cmd'][3, 0] = np.log(c-1)
            x = dict(G=np.ones((2, 3)))
            a, j, prob = probabilities(x, np.ones((6, 2, 8)), np.ones((6, 4)), p)
            np.testing.assert_allclose(prob[:, 0], .5)
            np.testing.assert_allclose(prob.sum(1), 1.)
            self.assertEqual(len(a), 12)

    def test_axis_preserves_additive_field(self):
        y, x = np.indices((15, 26))
        v = (x+y).reshape(-1, 1).astype(float)
        model = dict(H=np.ones((1, 32)), G=np.ones((1, 32)))
        obs = dict(H=v, G=2*v)
        np.testing.assert_allclose(field(obs, model, 'axis'), field(obs, model, None))
        np.testing.assert_allclose(field(obs, model, 'slot')[:, 0, :1], v.mean()+2*v)
        np.testing.assert_allclose(field(obs, model, 'shift')[0, 0, 0], 13)
