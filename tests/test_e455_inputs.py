import unittest

import numpy as np

from experiments.E4_53_segment import scene
from experiments.E4_55_evidence import inputs


class PairedHistoryTests(unittest.TestCase):
    def test_exact_anchors_and_unchanged_collision_geometry(self):
        for seed in inputs.LAYOUTS:
            a = scene.make_layout(seed)
            b = inputs.motion(a)
            np.testing.assert_array_equal(a.poses[::4], b.poses[::4])
            t = inputs.pace(seed)
            np.testing.assert_array_equal(t[::4], np.arange(0, 13, 4))
            np.testing.assert_allclose(b.poses[:, 0, 3], 0.)
            np.testing.assert_allclose(b.poses[:, 2, 3], 1.)
            np.testing.assert_allclose(np.linalg.det(b.poses[:, :3, :3]), 1.)
            self.assertEqual((np.diff(t) > 0).sum(), 12)
            for state in scene.STATES:
                self.assertEqual(scene.truth(a, state), scene.truth(b, state))

    def test_balanced_polarity(self):
        seeds = inputs.LAYOUTS
        for bit in (1, 2, 4):
            for flag in (False, True):
                s = [inputs.polarity(k) for k in seeds if bool(k & bit) == flag]
                self.assertEqual((len(s), sum(s)), (12, 0))

    def test_render_masks_and_knot_pixels_on_development_example(self):
        a = scene.make_layout(scene.LAYOUTS["dev"][0])
        b = inputs.motion(a)
        f = []
        for spec in (a, b):
            rgb, counts = scene.render(spec, "UV", scene.background(spec))
            masks = inputs.near_mask(spec, "UV", counts)
            self.assertEqual(len(masks), 13)
            self.assertEqual(masks[0], masks[-1])
            self.assertGreater(len(set(masks)), 1)
            f.append(rgb)
        np.testing.assert_array_equal(f[0][::4], f[1][::4])
        self.assertTrue((f[0] != f[1]).any())
