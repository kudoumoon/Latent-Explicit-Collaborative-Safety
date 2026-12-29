import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C9_motion import cross_read as q


class OfflineReadTests(unittest.TestCase):
    def test_control_and_frozen_substitution(self):
        geo = dict(sites=np.ones((1, 1, 1, 1)), accel=np.array([[1., -1.]]),
                   velocity=np.zeros((1, 2)))
        states = [dict(H=i, Z=i+10) for i in range(3)]
        weights = {k: np.array([.25, 1.]) for k in q.SPECS}

        def stub(t, p):
            return {name: np.array([t+v]) for v, name in enumerate(('local', 'global', 'shift'))}

        with patch.object(q, 'describe_all', stub):
            z = q.response(geo, states, weights, 7, np.array([1., 0.]), np.array([1, 0]))
        np.testing.assert_array_equal(z['H_local'][:, 1], [1.25, 2.25, 3.25])
        np.testing.assert_array_equal(z['H_local_replace'][:, 0], [-2.25, -3.25, -4.25])
        np.testing.assert_array_equal(z['template_local'][:, 0], [-7.25]*3)

    def test_empty_geometry(self):
        geo = dict(sites=np.zeros((0, 13, 30, 52)), accel=np.zeros((0, 2)),
                   velocity=np.zeros((0, 2)))
        weights = {k: np.array([1., 2.]) for k in q.SPECS}
        z = q.response(geo, [{}]*3, weights, None, np.array([2., 9.]), np.array([1, 0]))
        for rows in z.values():
            np.testing.assert_array_equal(rows, [[9., 2.]]*3)
