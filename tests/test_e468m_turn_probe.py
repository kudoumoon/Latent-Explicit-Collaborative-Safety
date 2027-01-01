import unittest

import numpy as np

from experiments.E4_68M_relations.turn_probe import verify, rotate


class Chord(unittest.TestCase):
    def test_rotation_with_translation(self):
        angle = np.array([-.8, -.4, -.2])
        c, s = np.cos(angle), np.sin(angle)
        affine = np.zeros((1, 3, 3, 4))
        affine[0, :, 0, 0] = affine[0, :, 1, 1] = c
        affine[0, :, 1, 0] = s
        affine[0, :, 0, 1] = -s
        affine[0, :, 2, 2] = 1
        affine[..., 3] = [.1, -.2, .3]
        point = np.array([[[.4, 0., 0.], [2., 1., 3.], [.3, -.5, 1.]]])
        mask = np.array([[True, False, True]])
        past = np.einsum('htij,hnj->htni', affine[..., :3], point)+affine[:, :, None, :, 3]
        inv = verify(point, past, affine, mask)
        delta = past-point[:, None]
        changed = rotate(delta, inv, mask)
        np.testing.assert_array_equal(changed[:, :, 1], delta[:, :, 1])
        np.testing.assert_allclose(np.linalg.norm(changed, axis=-1), np.linalg.norm(delta, axis=-1))
        self.assertGreater(np.max(np.abs(changed-rotate(delta, affine[..., :3], mask))), .1)

    def test_translation(self):
        delta = np.ones((2,3,7,3))*.4
        matrix = np.broadcast_to(np.eye(3), (2,3,3,3))
        np.testing.assert_array_equal(rotate(delta, matrix, np.ones((2,7), bool)), delta)
