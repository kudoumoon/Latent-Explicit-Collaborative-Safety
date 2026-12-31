import unittest

import numpy as np

from experiments.E4_68M_relations import rigid_oracle as r


class RigidOracle(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0., 1.], [1., 0., 1.], [0., 2., 1.]])
        self.rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

    def test_planar_inverse_and_order(self):
        transforms = []
        for t in (1., .5, .25):
            y = self.x @ self.rot.T + [t, 0., 0.]
            fit, rank, _ = r.kabsch(self.x, y)
            self.assertEqual(rank, 2)
            np.testing.assert_allclose(fit[:, :3], self.rot, atol=1.e-12)
            transforms.append(fit)
        track = r.inverse_track(self.x, np.stack(transforms))
        for i, t in enumerate((.25, .5, 1.), 1):
            np.testing.assert_allclose(track[:, i], (self.x-[t, 0., 0.]) @ self.rot,
                                       atol=1.e-12)

    def test_no_reflection_or_arbitrary_axis(self):
        points = np.vstack((self.x, [0., 0., 4.]))
        fit, rank, _ = r.kabsch(points, -points)
        self.assertEqual(rank, 3)
        self.assertAlmostEqual(np.linalg.det(fit[:, :3]), 1.)
        for n in (0, 1, 2):
            self.assertIsNone(r.kabsch(points[:n], points[:n])[0])

    def test_window_does_not_wrap_or_invent(self):
        old = np.zeros((3, 1560, 3))
        old[:, 51] = [0., 0., 1.]
        old[0, 7] = [0., 0., 2.]
        old[1, 8] = [0., 0., 1.]
        old[2, 0] = [0., 0., 1.]
        addr = r.nearest(np.array([0]), np.repeat(self.x[None, :1], 3, 0), old)
        np.testing.assert_array_equal(addr[:, 0], [7, -1, 0])

    def test_candidate_permutation_and_missing_history(self):
        xyz = np.zeros((1, 4, 1560, 3))
        xyz[:, :, :3] = self.x
        past = xyz[:, :-1].copy()
        active = xyz[:, -1, :, 2] > 0
        action = np.array([[[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]]])
        exact = r.predict(xyz, past, active, action, False)
        reverse = r.predict(xyz, past, active, action[:, ::-1], True)
        np.testing.assert_allclose(reverse['gap'][:, ::-1], exact['gap'], atol=1.e-12)
        self.assertLess(exact['gap'][0, 0], -.001)
        xyz[0, 1] = 0.
        missing = r.predict(xyz, past, active, action, True)
        self.assertTrue(np.isnan(missing['gap']).all())
        self.assertTrue((missing['addr'][:, 1] == -1).all())

    def test_censored_bits_and_swap(self):
        bounds = np.array([[-.002, -.001], [.002, .001]])
        label = r.label_bits(bounds, bounds)
        np.testing.assert_array_equal(label, [[1, -1], [0, -1]])
        code = np.array([[2, 0], [0, 0]])
        pred = dict(gap=np.array([[-.01, -.01], [.01, -.01]]),
                    affine=np.zeros((2, 3, 3, 4)), rank=np.ones((2, 3), int)*2,
                    addr=np.zeros((2, 3), int), error_m=np.zeros((2, 3)))
        stats, ledger = r.evaluate(pred, label, np.ones((2, 1), bool), code,
                                   code < 0, np.array([[0, 0, 1, 0]]))
        self.assertEqual((stats['unknown'], stats['false'], stats['matched']), (2, 0, 2))
        self.assertEqual(stats['swap'], 1)
        np.testing.assert_array_equal(ledger['alarm'], [[1, 1], [0, 1]])
