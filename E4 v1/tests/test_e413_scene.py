"""E4.13 geometry and observability fixtures outside the development panel."""
import json
import unittest

import numpy as np

from experiments.E4_13_association import scene


def signatures(frames):
    return [tuple(f[k].tobytes() for k in sorted(f)) for f in frames]


class AssociationTests(unittest.TestCase):
    def test_timeline_and_cargo_offsets(self):
        self.assertEqual(scene.SEEDS, tuple(range(41301, 41313)))
        self.assertEqual(scene.WORLDS, tuple(f'{i:04b}' for i in range(16)))
        meta = scene.generate(822, '1010')
        json.dumps(meta, allow_nan=False)
        boxes = np.asarray(meta['solids'])
        self.assertEqual(boxes.shape, (24, 7, 6))
        self.assertEqual(meta['poses'][0], [-1.05, 0., 0.])
        self.assertAlmostEqual(meta['poses'][1][0], -1.05*(1.-7/27))
        np.testing.assert_array_equal(meta['poses'][3:], np.zeros((21, 3)))
        np.testing.assert_array_equal(boxes[[0, 6, 9, 14, 18, 21, 22, 23], 1, 3],
                                      [2.1, 2.1, 3.1, 3.1, 1.55, 1.55, 1.425, 1.3])
        self.assertEqual(boxes[9, 4, 3], 1.55)
        self.assertLess(boxes[0, 0, 4], 0.)
        self.assertGreater(boxes[-1, 0, 1], 0.)
        self.assertEqual(boxes[0, 1, 1], -boxes[-1, 1, 4])
        for i, offsets in ((1, [.01, .43]), (4, [.01, .19])):
            for j, offset in enumerate(offsets, i+1):
                np.testing.assert_allclose(boxes[:, i, 3]-boxes[:, j, 3], offset)
                np.testing.assert_allclose(boxes[:, j, 3]-boxes[:, j, 0], .11)
                np.testing.assert_array_equal(boxes[:, j, 2], boxes[:, i, 5])
        mirror = scene.generate(823, '1010')
        self.assertGreater(mirror['solids'][0][0][1], 0.)
        self.assertEqual(mirror['solids'][9][4][3], 3.10)
        with self.assertRaises(ValueError):
            scene.generate(823, 'unknown')

    def test_identical_loads_hide_swap_but_reverse_path_labels(self):
        for seed in (824, 825):
            stationary = scene.generate(seed, '1001')
            swapped = scene.generate(seed, '1011')
            frames = scene.render(swapped)
            self.assertEqual(signatures(frames), signatures(scene.render(stationary)))
            self.assertEqual(signatures(frames), signatures(scene.render(scene.generate(seed, '1111'))))
            self.assertEqual(set(frames[0]), {'rgb', 'depth', 'valid', 'K', 'camera_to_world'})
            self.assertEqual(frames[0]['depth'].dtype, np.float64)
            np.testing.assert_array_equal(frames[0]['K'][:2, 2], [39.5, 29.5])
            for f in frames[6:19]:
                np.testing.assert_array_equal(f['depth'], .26)
                np.testing.assert_array_equal(f['rgb'], 128)
            for meta, expected in ((stationary, (-.08, .12)), (swapped, (.12, -.08))):
                gaps = scene.truth(meta, scene.paths())
                self.assertAlmostEqual(gaps['plus'], expected[0])
                self.assertAlmostEqual(gaps['minus'], expected[1])
                self.assertEqual(meta['targets']['plus']['cargo'], 'A')
                self.assertEqual(meta['targets']['minus']['cargo'], 'A')

    def test_distinct_loads_reappear(self):
        before = scene.generate(826, '1100')
        after = scene.generate(826, '1110')
        a, b = [signatures(scene.render(m)) for m in (before, after)]
        self.assertEqual(a[:19], b[:19])
        self.assertNotEqual(a[-1], b[-1])
        self.assertEqual(after['targets']['plus'], dict(length=.98, cargo='B'))
        self.assertEqual(after['targets']['minus'], dict(length=1.18, cargo='A'))
        margins = scene.clearances(after)
        self.assertAlmostEqual(margins['executed_m'], .06)
        self.assertAlmostEqual(margins['carts_m'], .37)
        # At the end, X intervals overlap and the withdrawn screen's inner
        # Y edge is closer than its 0.25 m separation during the crossing.
        self.assertAlmostEqual(margins['screen_carts_m'], 1. - after['solids'][-1][4][4])
        self.assertEqual(margins['floor_m'], 0.)
        self.assertGreater(margins['walls_ceiling_m'], 0.)

    def test_continuous_obstructions_and_support(self):
        # Two safe endpoint snapshots would conceal a transverse collision.
        meta = scene.generate(827, '0000')
        for index in (1, 2, 3, 4, 5, 6):
            box = meta['solids'][4][index]
            box[1], box[4] = -box[4], -box[1]
        with self.assertRaisesRegex(ValueError, 'separating face'):
            scene.clearances(meta)
        meta = scene.generate(827, '0010')
        for boxes in meta['solids']:
            boxes[2][2] += .01
            boxes[2][5] += .01
        with self.assertRaisesRegex(ValueError, 'supported'):
            scene.clearances(meta)
        meta = scene.generate(827, '0010')
        meta['poses'][8][0] = .10
        with self.assertRaisesRegex(ValueError, 'executed motion'):
            scene.truth(meta, scene.paths())
        with self.assertRaisesRegex(ValueError, 'screen'):
            scene.render(meta)
