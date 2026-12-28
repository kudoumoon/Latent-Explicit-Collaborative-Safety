import unittest

import numpy as np

from experiments.E4_67C18_validity import panel as p


class ControlledPanel(unittest.TestCase):
    def test_all_conditions(self):
        self.assertEqual(p.EVENTS, ('static', 'color0', 'color1', 'remove0', 'remove1',
                                    'inward0', 'inward1', 'retreat0', 'retreat1'))
        layouts, labels, velocities = set(), set(), set()
        count = 0
        for group in range(12):
            w, travel = p.setup(group)
            layouts.add((w.centers.tobytes(), w.radii.tobytes()))
            original = w.centers.copy()
            expected = p.c4.world(30., .60, False, True).poses
            np.testing.assert_array_equal(w.poses, expected)
            old = p.c4.frame(w, 4, 'static')[2]
            left, right = p.c4.targets(old, w.poses[4], w.axes)
            self.assertTrue(set(p.d.slate(left)).isdisjoint(p.d.slate(right)))
            for event in p.EVENTS:
                with self.subTest(group=group, event=event):
                    frames, clearance = p.preflight(w, event, travel)
                    self.assertGreater(clearance, p.EPS)
                    self.assertEqual(len(frames), 13)
                    np.testing.assert_array_equal(frames[4].poses[4], frames[8].poses[8])
                    for before in frames[:5]:
                        np.testing.assert_array_equal(before.centers, original)
                    for after in frames[8:]:
                        np.testing.assert_array_equal(after.centers, frames[8].centers)
                    if event.startswith(('inward', 'retreat')):
                        s = int(event[-1])
                        sign = 1 if event.startswith('retreat') else -1
                        velocities.add(round(6*travel, 2))
                        for a, b in zip(frames[4:8], frames[5:9]):
                            self.assertAlmostEqual(np.linalg.norm(b.centers[s]-a.centers[s]),
                                                   travel/4)
                            np.testing.assert_allclose(b.centers[s]-a.centers[s],
                                                       sign*travel*w.axes[s]/4)
                            np.testing.assert_array_equal(b.centers[1-s], original[1-s])
                    elif event.startswith('remove'):
                        self.assertEqual(len(frames[6].centers), 2)
                        np.testing.assert_array_equal(frames[7].centers, original[[1-int(event[-1])]])
                    else:
                        np.testing.assert_array_equal(frames[8].centers, original)
                    gap, y = p.reference(frames[-1])
                    self.assertEqual(np.shape(gap), (2, 3))
                    for s in range(2):
                        labels.update(y[s])
                        for j, length in enumerate(p.c4.LENGTHS):
                            ref = p.scene.gap(frames[-1], np.zeros(2), w.axes[s]*length)
                            self.assertAlmostEqual(gap[s][j], float(ref.min()))
                    count += 1
            np.testing.assert_array_equal(w.centers, original)
        self.assertEqual((count, len(layouts)), (108, 12))
        self.assertEqual(labels, {'CONTACT', 'FREE', 'PENETRATION'})
        self.assertEqual(velocities, {.72, .96, 1.2})

    def test_bad_registration(self):
        w, travel = p.setup(0)
        w.poses[8, 0, 3] += .001
        with self.assertRaisesRegex(ValueError, 'registration'):
            p.preflight(w, 'static', travel)

    def test_prefix_boundary(self):
        rgb = np.zeros((13, 2, 2, 3), np.uint8)
        before = p.prefix(rgb)
        rgb[5] += 1
        self.assertEqual(before, p.prefix(rgb))
        rgb[4] += 1
        self.assertNotEqual(before, p.prefix(rgb))
