import unittest

import numpy as np

from experiments.E4_68M_relations import segment_stress as s


class StressTest(unittest.TestCase):
    def test_counts_on_changing_part(self):
        x = np.array([[True, False, True, False, False, False]]*3)
        p = np.ones((3, 1, 6), bool)
        p[:, :, -1] = False
        def sample():
            return s.randomize(np.random.default_rng(12), x, p, np.arange(6))
        shuffled = sample()
        np.testing.assert_array_equal(shuffled, sample())
        self.assertTrue((shuffled[:, :, :3].sum(-1) == 2).all())
        self.assertFalse(shuffled[:, :, 3:].any())

    def test_effect_is_segment_specific(self):
        prior = np.array([.7, .9])
        parts = np.array([[True, False], [False, True], [False, True]])
        removed = np.zeros((3, 3, 2), bool)
        removed[1, 1, 1] = True
        removed[2, 1:, 1] = True
        np.testing.assert_array_equal(s.read(prior, parts.any(0), parts, removed), [.9, .9, .7])

    def test_partial_event_does_not_imply_complete_success(self):
        y = np.zeros((3, 34), bool)
        y[0, 0] = True
        group = np.zeros(3, int)
        use = np.ones(3, bool)
        self.assertEqual(s.metrics(y, ~y, group, use, y[None])[0, -1], 1)
        use[1] = False
        self.assertEqual(s.metrics(y, ~y, group, use, y[None])[0, -1], 0)
