"""Synthetic geometry and accounting only."""
import unittest

import numpy as np

from experiments.E4_67C14_relations import dense as d


class Dense(unittest.TestCase):
    def test_geometry_and_ambiguity(self):
        tri = np.array([[[0., -.5, .5], [0., .5, .5], [0., 0., 1.5]]])
        model = (tri, .5, np.zeros((1, 2)), np.zeros(1))
        raw = np.array([[0., 0., 0.], [.01, 0., 0.], [.011, 0., 0.],
                        [0., .5, 0.], [0., 0., 0.], [0., 0., 5.]])
        valid = np.array([1, 1, 1, 1, 0, 1], bool)
        axes = np.zeros((2, 121, 2))
        axes[1, :, 0] = .199
        actions = np.zeros((2, 2))
        upper = d.h.surface.distance(tri, axes.reshape(-1, 2)).reshape(2, 121)-.2
        args = (axes, actions, upper)
        pix, distance, proof, double = d.frame(raw, valid, 0, (None, model), *args)
        np.testing.assert_array_equal(pix, [0, 1])
        np.testing.assert_allclose(distance, [0., .01])
        np.testing.assert_array_equal(proof, [[1, 1], [0, 0]])
        self.assertEqual(double.size, 0)
        pix, _, proof, double = d.frame(raw, valid, 0, (model, model), *args)
        self.assertEqual(pix.size, 0)
        self.assertEqual(proof.shape, (2, 0))
        np.testing.assert_array_equal(double, [0, 1])

    def test_grid_requires_zeros_too(self):
        ref = dict(valid=np.array([True, True]), role=np.array([1, -1]),
                   distance=np.array([[1., 0.], [0., 0.]]), proof=np.array([[True, False]]))
        args = (np.array([1, 3]), np.ones(4, bool), np.array([0, 1]), np.zeros(2),
                np.array([[False, True]]), np.array([3]), ref)
        d.replay(*args)
        ref['proof'][0, 1] = True
        with self.assertRaisesRegex(ValueError, 'replay'):
            d.replay(*args)

    def test_windows_and_shared_history(self):
        data = dict(history=np.array([0, 0, 1, 2]), counts=np.zeros((3, 49, 3), int),
                    hits=np.zeros((4, 49), int), group=np.arange(3), scene=np.arange(3))
        data['counts'][0, [44, 45], 1] = 1
        data['counts'][1, 48, 1] = 1
        data['hits'][[0, 0, 1, 2], [44, 45, 45, 48]] = 1
        result = d.summarize(data, np.ones(4, bool))
        self.assertEqual(result['windows']['slots']['proxies'], 1)
        self.assertEqual(result['windows']['slots']['proxy_candidates'], 2)
        self.assertEqual(result['windows']['past']['proved'], 2)
        self.assertEqual(result['stages']['proof']['combinations'], [1, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(result['stages']['proof']['additional_past'], 1)
