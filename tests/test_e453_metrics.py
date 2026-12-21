import unittest

import numpy as np

from experiments.E4_53_segment import metrics, scene, score


class MetricTests(unittest.TestCase):
    @staticmethod
    def grid():
        encoded = np.zeros((9, 2, 3))
        for i, state in enumerate(scene.STATES):
            for k, path in enumerate("UV"):
                encoded[i, k, 1:] = [int(x == path) for x in state]
        return encoded

    def test_full_grid_and_strict_ties(self):
        samples = self.grid()
        values, checks = metrics.layout_record(samples, None)
        self.assertEqual(len(checks), 10)
        self.assertEqual(values["near_hit"], 1.)
        self.assertEqual(values["far_hit"], 1.)
        self.assertEqual(values["both"], 1.)
        self.assertEqual(values["near_pair_hit"], 1.)
        self.assertEqual(values["far_pair_hit"], 1.)
        self.assertEqual(values["near_with_rival_far"], 0.)
        self.assertEqual(values["near_selectivity"], 1.)
        self.assertEqual(values["far_selectivity"], 1.)
        samples[:, :, 2] = 0.
        near, _ = metrics.layout_record(samples, None)
        self.assertEqual(near["hit"], .6)
        self.assertEqual(near["far_tie"], 1.)
        self.assertEqual(near["both"], 0.)

    def test_earlier_contact_excluded_from_far_comparison(self):
        samples = self.grid()
        samples[0, 0, 2] = -500
        samples[4, 1, 2] = -500
        self.assertTrue(all(c["hit"] for c in metrics.contrasts(samples)))
        values, _ = metrics.layout_record(samples[:, ::-1], None)
        self.assertEqual(values["hit"], 0.)

    def test_official_is_not_a_hazard(self):
        p = np.array([[.8, .9, .5]])
        raw, risk, event, called = metrics.streams("prediction", p)
        self.assertIsNone(event)
        np.testing.assert_allclose(raw, [[.2, -.1, .4]])
        np.testing.assert_allclose(risk, [[.2, .1, .5]])
        np.testing.assert_equal(called, [[False, False, True]])

    def test_sweep_and_errors(self):
        spec = scene.make_layout(453001)
        xy = [scene.centers(spec, name) for name in scene.STATES]
        commands = np.array([[[*axis, a, b] for a, b in ((0, .4), (.4, .6), (.6, .8))]
                             for axis in spec.axes])
        target = np.array([r["target"] for name in scene.STATES for r in scene.truth(spec, name)])
        physical = metrics.physical(xy, [commands]*len(xy))
        np.testing.assert_equal(physical, np.arange(3) >= target[:, None])
        raw, risk, event, call = metrics.streams("scene", physical)
        counts = metrics.error_counts(risk, call, physical.astype(bool), False)
        self.assertEqual(counts["false_safe"] + counts["false_block"], 0)
        self.assertEqual(counts["block"], 16)
        self.assertEqual(raw.sum(), 10)
