import unittest

import numpy as np

from wms.evidence_link import Support, proximity, targets


class TestLink(unittest.TestCase):
    def test_open(self):
        prior = Support('x', 2, (6, 8, 9))
        self.assertEqual(targets('x', 3, prior, 'pair'), (8, 9))
        self.assertEqual(targets('x', 3, prior, 'reverse'), (22, 23))
        self.assertEqual(targets('x', 3, Support('x', 2, (6,)), 'pair'), tuple(range(7, 25)))
        for key, t in [('y', 3), ('x', 4), ('x', 1)]:
            with self.assertRaises(ValueError):
                targets(key, t, prior, 'pair')

    def test_clock(self):
        points = np.zeros((4, 2, 3))
        points[:, 0, 2] = [0., .25, .5, 1.]
        points[:, 1, 2] = .5
        rotation = np.diag([-1., 1., -1.])
        d = proximity(points, rotation, np.array([0., 1.]))
        np.testing.assert_allclose(d[:, 0], 1.)
        self.assertEqual(d[:, 1].argmax(), 11)
        self.assertLess(d[-1, 1], .2)

