"""Interface and geometry fixtures disjoint from the registered panel."""
import json
import unittest

import numpy as np

from experiments.E4_02_history import scene


class PairedRoomTests(unittest.TestCase):
    def test_hidden_then_visible_then_hidden(self):
        rgb = {w: scene.render(123, w) for w in 'OLR'}
        self.assertEqual(rgb['O'].shape, (13, 480, 832, 3))
        self.assertEqual(rgb['O'].dtype, np.uint8)
        self.assertEqual(scene.Y[0], scene.Y[-1])
        for w in 'LR':
            np.testing.assert_array_equal(rgb[w][[0, 1, 11, 12]], rgb['O'][[0, 1, 11, 12]])
            for i in (4, 8):
                self.assertTrue(np.any(rgb[w][i] != rgb['O'][i]))
        np.testing.assert_array_equal(rgb['L'], rgb['R'][:, :, ::-1])

    def test_depth_coordinates(self):
        room = scene._room(456, 'L')
        obs = list(scene._observations(room))
        self.assertEqual(len(obs), 13)
        k = obs[6].K
        self.assertAlmostEqual(k[0, 0] / 80, k[1, 1] / 60 * 480 / 832)
        self.assertEqual(k[0, 2], 39.5)
        self.assertEqual(k[1, 2], 29.5)
        self.assertAlmostEqual(obs[6].depth[30, 0] * 39.5 / k[0, 0], room.near)
        np.testing.assert_array_equal(obs[-1].depth, obs[0].depth)
        np.testing.assert_array_equal(obs[0].camera_to_world[:3, 2], [0., -1., 0.])

    def test_isolated_truth_and_dense(self):
        for world, expected in [('O', (False, False)), ('L', (True, False)), ('R', (False, True))]:
            room = scene._room(456, world)
            paths = {a: np.array([[0., 0., 1.], [x, 0., 1.]])
                     for a, x in [('left', -.92), ('right', .92)]}
            dense = scene._dense(list(scene._observations(room)), paths)
            for side, hit in zip(paths, expected):
                self.assertEqual(scene._truth(room, paths[side])['state'] == 'PENETRATION', hit)
                self.assertEqual(dense[side]['state'] == 'PENETRATION', hit)
                self.assertEqual(dense[side]['decision'], 'REJECT' if hit else 'UNKNOWN')
                self.assertIsNone(dense[side]['missing'])

    def test_memory_api(self):
        results = scene.explicit(789, 'R')
        json.dumps(results, allow_nan=False)
        self.assertEqual(results['truth']['right']['state'], 'PENETRATION')
        self.assertEqual(results['truth']['left']['state'], 'FREE')
        for name, limit in [('v1', 41280), ('v3', 19520)]:
            arm = results[name]
            self.assertLessEqual(arm['payload_bytes'], arm['peak_payload_bytes'])
            self.assertLessEqual(arm['peak_payload_bytes'], limit)
            for side in ('left', 'right'):
                self.assertLessEqual(arm[side]['missing'], arm[side]['required'])
                if arm[side]['missing']:
                    self.assertNotEqual(arm[side]['decision'], 'PASS')
