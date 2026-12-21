import unittest
from collections import Counter

import numpy as np

from experiments.E4_53_segment import scene


class SceneTests(unittest.TestCase):
    def test_camera_direction_and_relative_command(self):
        from experiments.E4_53_segment.pack import to_ue
        from experiments.E4_53_segment.capture import pose_input
        from nopeworld.head.candidates import candidate_world_poses
        for seed in scene.LAYOUTS["dev"]:
            spec = scene.make_layout(seed)
            ue = to_ue(spec.poses)
            np.testing.assert_allclose(ue[0, :3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            cv = pose_input(ue)
            side = 1 if seed % 2 else -1
            np.testing.assert_allclose(cv[4, :3, 2], [side, 0, 0], atol=1e-8)
            relative = np.linalg.inv(cv[0]) @ cv[4]
            self.assertAlmostEqual(relative[2, 3], spec.poses[4, 1, 3])
            for j, axis in enumerate(spec.axes):
                poses = np.broadcast_to(cv[-1], (5, 4, 4)).copy()
                d = np.linspace(0., .8, 5)
                poses[:, :2, 3] = d[:, None] * axis
                bank = to_ue(candidate_world_poses(poses, d, first=False))
                controls = np.linalg.inv(cv[-1]) @ pose_input(bank)
                disp = controls[[3, 2, 0], -1, :3, 3]
                np.testing.assert_allclose(disp, np.outer(scene.LENGTHS, [axis[0], 0., axis[1]]))
                self.assertTrue(np.all(disp[:, 2] * (1 if j == 0 else -1) > 0))

    def test_targets(self):
        for panel in scene.LAYOUTS.values():
            counts = Counter()
            for seed in panel:
                layout = scene.make_layout(seed)
                for state in scene.STATES:
                    for row in scene.truth(layout, state):
                        counts[row["target"]] += 1
                        self.assertNotIn("CONTACT", row["physical"])
                self.assertTrue(np.array_equal(layout.poses[0], layout.poses[-1]))
            self.assertEqual(counts, {1: len(panel)*6, 2: len(panel)*4, 3: len(panel)*8})

    def test_projection_and_visibility(self):
        layout = scene.make_layout(453001)
        bg = np.zeros((13, scene.H, scene.W, 3), dtype=np.uint8)
        for state in ("UU", "XX", "UV", "VU", "VV"):
            frame, counts = scene.render(layout, state, bg)
            self.assertTrue((counts.max(0) > 500).all())
            np.testing.assert_array_equal(np.any(frame != bg, axis=3).sum((1, 2)), counts.sum(1))

    def test_full_capsule(self):
        p = np.array([[.74, 0.]])
        for x, g in [(.4, .10), (.5, 0.), (.6, -.10), (.8, -.24)]:
            self.assertAlmostEqual(scene.gap(p, np.array([1., 0.]), x), g)
