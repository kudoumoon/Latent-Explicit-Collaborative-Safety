import unittest

import numpy as np

from experiments.E4_53_segment import scene
from experiments.E4_54_phase import inputs


class LockedPanelTests(unittest.TestCase):
    def test_observation_contract(self):
        spec = scene.make_layout(scene.LAYOUTS["dev"][0])
        rgb, _ = scene.render(spec, "UV", scene.background(spec))
        inputs.validate(dict(rgb=rgb, pose=inputs.to_ue(spec.poses),
                             camera=inputs.K, commands=inputs.commands(spec)))

    def test_continuous_clearance(self):
        self.assertEqual(len(inputs.FRESH), 24)
        self.assertTrue(set(inputs.FRESH).isdisjoint(scene.LAYOUTS["main"]+scene.LAYOUTS["dev"]))
        values = []
        for seed in inputs.FRESH:
            spec = scene.make_layout(seed)
            for state in scene.STATES:
                truth = scene.truth(spec, state)
                for path, unit in enumerate(spec.axes):
                    for j, length in enumerate(scene.LENGTHS):
                        # Independent dense bound. This is an engineering check, not the label source.
                        t = np.linspace(0, length, 1001)
                        r = scene.centers(spec, state)[:, None, :] - np.outer(t, unit)
                        g = np.linalg.norm(r, axis=-1).min() - scene.BODY - scene.POST
                        self.assertLessEqual(abs(g-truth[path]["gap_m"][j]), length/2000+1e-9)
                    values.append(truth[path]["target"])
        self.assertEqual(np.bincount(values).tolist(), [0, 144, 96, 192])

    def test_command_identity(self):
        from experiments.E4_53_segment.features import actions
        for seed in inputs.FRESH:
            layout = scene.make_layout(seed)
            obs = {"commands": inputs.commands(layout), "pose": inputs.to_ue(layout.poses)}
            result = actions(obs, "fresh")
            np.testing.assert_allclose(result[:, 0, :2], layout.axes)
            np.testing.assert_allclose(result[0, :, 3], scene.LENGTHS)
