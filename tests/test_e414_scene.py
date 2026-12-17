"""Disjoint synthetic scenes for sensor calibration and extent leakage checks."""
import unittest

import numpy as np

from experiments.E4_13_association import scene as motion
from experiments.E4_14_material import scene


def signature(frame):
    return tuple((k, a.shape, a.dtype.str, a.tobytes()) for k, a in sorted(frame.items()))


class MaterialSceneTests(unittest.TestCase):
    def test_structural_controls_and_continuous_sweep(self):
        self.assertEqual(scene.SEEDS, tuple(range(41401, 41413)))
        self.assertEqual(scene.WORLDS, tuple(f'{i:04b}' for i in range(16)))
        routes = scene.paths()
        np.testing.assert_array_equal(routes['contact'], [[0, 0, 1], [3.70, 0, 1]])
        np.testing.assert_array_equal(routes['clear'][1], [.5, 0., 1.])
        for seed, world, side in [(831, '1100', 'plus'), (832, '1111', 'minus')]:
            meta = scene.generate(seed, world)
            self.assertEqual(meta['targets'][side], dict(length=1.18, cargo='A'))
            boxes = np.asarray(meta['solids'])
            self.assertEqual(boxes.shape, (24, 5, 6))
            for j in (1, 3):
                np.testing.assert_allclose(boxes[:, j, 3] - boxes[:, j+1, 0], .55)
                np.testing.assert_allclose(boxes[:, j, 3] - boxes[:, j+1, 3], .01)
                np.testing.assert_array_equal(boxes[:, j+1, 2], .80)
                np.testing.assert_array_equal(boxes[:, j+1, 5], 1.30)
            self.assertAlmostEqual(scene.clearances(meta)['executed_m'], .06)
            result = scene.truth(meta, routes)
            self.assertAlmostEqual(result['contact'], 0.)
            self.assertGreater(result['clear'], .001)
            self.assertAlmostEqual(result[side], -.08)
            self.assertAlmostEqual(result['minus' if side == 'plus' else 'plus'], .12)

    def test_fractional_camera_and_motion(self):
        meta = scene.generate(833, '0010')
        self.assertEqual(scene.position(0), (-1.05, 2.10))
        self.assertEqual(scene.position(23), (0., 1.30))
        self.assertAlmostEqual(scene.position(.5)[0], -1.05*(1-2/27))
        self.assertAlmostEqual(scene.position(22.5)[1], 1.55 - .25*27/32)
        for tick in (-.1, 1.1, 21.99, 23.01, float('nan')):
            with self.assertRaises(ValueError):
                scene.view(meta, tick)
        f = scene.view(meta, .5)
        self.assertEqual(set(f), {'rgb', 'K', 'depth', 'valid', 'camera_to_world'})
        self.assertEqual(f['depth'].shape, (480, 832))
        self.assertEqual(f['depth'].dtype, np.float64)
        self.assertTrue(f['valid'].all())
        np.testing.assert_array_equal(f['K'][:2, 2], [415.5, 239.5])
        self.assertAlmostEqual(f['K'][0, 0], 640 * 480 / 720)
        np.testing.assert_array_equal(np.unique(f['rgb']), [128, 192])
        eye = scene.position(.5)[0]
        self.assertEqual(f['camera_to_world'][0, 3], eye)
        self.assertAlmostEqual(f['depth'][239, 415], 3.9-eye)
        # The near X face spans several centre-height pixels. Its depth at
        # 22.5 is set by the cubic motion, not the mean of the adjacent frames.
        late = scene.view(meta, 22.5)
        self.assertTrue(np.any(late['depth'][239] == scene.position(22.5)[1]-.55))

    def test_all_worlds_share_the_untextured_final_view(self):
        self.assertNotIn(834, scene.SEEDS)
        def measurements(world):
            meta = scene.generate(834, world)
            frames = scene.render(meta)
            self.assertEqual(len(frames), 24)
            self.assertEqual(frames[-1]['depth'].shape, (60, 80))
            np.testing.assert_array_equal(frames[6]['depth'], .26)
            return signature(frames[-1]), signature(scene.view(meta, 23))

        reference = measurements('0000')
        for world in scene.WORLDS[1:]:
            with self.subTest(world=world):
                self.assertTrue(reference == measurements(world))

    def test_no_cargo_or_exchange_code_in_sensor(self):
        a = scene.generate(835, '1000')
        b = scene.generate(835, '1111')
        self.assertNotEqual(a['targets'], b['targets'])
        self.assertTrue(all(signature(f) == signature(g)
                            for f, g in zip(scene.render(a), scene.render(b), strict=True)))
        self.assertTrue(signature(scene.view(a, .75)) == signature(scene.view(b, .75)))
        self.assertTrue(signature(scene.view(a, 22.25)) == signature(scene.view(b, 22.25)))
        # Check the low-resolution ray convention against the original renderer.
        old = motion.generate(835, '1000')
        np.testing.assert_array_equal(scene.render(a)[0]['K'], motion.render(old)[0]['K'])

    def test_reject_displaced_cargo_and_obstructions(self):
        meta = scene.generate(836, '1110')
        for row in meta['solids']:
            row[2][2] += .01
            row[2][5] += .01
        with self.assertRaisesRegex(ValueError, 'cargo'):
            scene.clearances(meta)
        meta = scene.generate(836, '1110')
        meta['poses'][8][0] = .10
        with self.assertRaisesRegex(ValueError, 'obstructed'):
            scene.clearances(meta)
        meta = scene.generate(836, '1110')
        routes = scene.paths()
        routes['contact'][1, 0] = 3.5
        with self.assertRaisesRegex(ValueError, 'contact'):
            scene.truth(meta, routes)
