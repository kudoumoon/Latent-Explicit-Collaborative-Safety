"""Synthetic E4.12 structure checks, using only disjoint fixture seeds."""
import json
import unittest

import numpy as np

from experiments.E4_12_extent import scene


class ExtentTests(unittest.TestCase):
    def test_protocol_and_cart_motion(self):
        self.assertEqual(scene.SEEDS, tuple(range(41201, 41213)))
        self.assertEqual(scene.WORLDS, tuple(f'{i:04b}' for i in range(16)) + ('contact',))
        meta = scene.generate(811, '1001')
        json.dumps(meta, allow_nan=False)
        xs = np.asarray(meta['poses'])[:, 0]
        np.testing.assert_allclose(xs[:7], np.arange(-6, 1)*.175)
        np.testing.assert_array_equal(xs[6:], 0.)
        boxes = np.asarray(meta['solids'])
        self.assertEqual(boxes.shape, (13, 2, 6))
        np.testing.assert_allclose(boxes[:, 0, 3] - boxes[:, 0, 0], 1.18)
        np.testing.assert_allclose(boxes[:, 1, 3] - boxes[:, 1, 0], .98)
        np.testing.assert_allclose(boxes[:, :, 4] - boxes[:, :, 1], .12)
        np.testing.assert_allclose(boxes[:, :, 5], 1.40)
        np.testing.assert_allclose(boxes[:7, 0, 3], 2.10 - .10*np.arange(7))
        np.testing.assert_allclose(boxes[6:, 0, 3], 1.50)
        np.testing.assert_allclose(boxes[6:, 1, 3], [1.5]*4 + [1.4, 1.3, 1.3])
        self.assertNotEqual(boxes[0, 0, 1], -boxes[0, 1, 4])
        with self.assertRaises(ValueError):
            scene.generate(811, 'bad')

    def test_native_rays_and_observation_boundary(self):
        meta = scene.generate(812, '1011')
        frame = scene.render(meta)[6]
        self.assertEqual(set(frame), {'depth', 'K', 'camera_to_world', 'rgb', 'valid'})
        self.assertEqual(frame['rgb'].shape, (60, 80, 3))
        self.assertEqual(frame['rgb'].dtype, np.uint8)
        self.assertEqual(frame['depth'].dtype, np.float64)
        self.assertTrue(frame['valid'].all())
        np.testing.assert_array_equal(frame['K'][:2, 2], [39.5, 29.5])
        np.testing.assert_array_equal(frame['camera_to_world'][:3, :3],
                                      [[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        focal = 30 / np.tan(np.deg2rad(39.))
        self.assertAlmostEqual(frame['K'][0, 0], focal)
        plus, minus = meta['solids'][6]
        self.assertAlmostEqual(frame['depth'][29, 0], plus[1]*focal/39.5)
        self.assertAlmostEqual(frame['depth'][29, 79], -minus[4]*focal/39.5)
        self.assertAlmostEqual(frame['depth'][29, 39], 3.9)
        self.assertAlmostEqual(frame['depth'][59, 39], focal/29.5)
        np.testing.assert_array_equal(frame['rgb'][29, 0], frame['rgb'][29, 79])

    def test_visibility_intervals(self):
        def signatures(world):
            return [tuple(frame[k].tobytes() for k in sorted(frame))
                    for frame in scene.render(scene.generate(813, world))]

        a, length, arrival, contact = map(signatures, ('0000', '1100', '0011', 'contact'))
        for other in (length, arrival, contact):
            self.assertEqual(a[6:10], other[6:10])
        self.assertEqual(a[:6], arrival[:6])
        self.assertEqual(length[:6], contact[:6])
        self.assertEqual(a[10:], length[10:])
        self.assertNotEqual(a[:6], length[:6])
        self.assertNotEqual(a[10:], arrival[10:])

    def test_continuous_clearance_and_return(self):
        routes = scene.paths()
        np.testing.assert_array_equal(routes['plus'], [[0, 0, 1], [0, .75, 1], [0, 0, 1]])
        np.testing.assert_array_equal(routes['minus'], [[0, 0, 1], [0, -.75, 1], [0, 0, 1]])
        for world, expected in [('1011', (-.08, .12)), ('0101', (.32, -.08)),
                                ('1100', (.12, .12)), ('contact', (0., 0.))]:
            gaps = scene.truth(scene.generate(814, world), routes)
            np.testing.assert_allclose([gaps['plus'], gaps['minus']], expected, atol=1e-12)
