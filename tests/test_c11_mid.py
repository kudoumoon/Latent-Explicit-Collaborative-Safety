import unittest
import numpy as np
from experiments.E4_67C11_value import mid_check as mid
from experiments.E4_67C11_value.paired_check import verify


class MidTest(unittest.TestCase):
    def test_separate_unrelated_surfaces_can_pass(self):
        k = np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]])
        pose = np.tile(np.eye(4), (49, 1, 1))
        time = np.arange(49)/24
        ids = np.arange(4, 12)*1560 + 15*52 + 26
        d = np.full((49, 360, 624), 2., np.float32)
        # Stationary strip. An independent central patch appears at tick 16.
        d[:, :, 210:283] = 1.
        d[16:, :, 312:325] = 1.
        obs = verify(ids, k, pose, time, d, np.zeros((34, 3)))
        facts = {key: np.stack([v, v]) for key, v in obs.items()}
        values = mid.midpoint(facts, k, pose, time, d)
        i = list(map(tuple, mid.VELOCITIES)).index((.8, 0., 0.))
        self.assertTrue(values['locked'][:, 0, i].all())
        self.assertTrue(values['accepted'][:, 0, i].all())
        self.assertFalse(values['accepted'][:, 0, 8-i].any())
        self.assertTrue((values['midpoint'] % 4 == 2).all())
        empty = mid.midpoint(facts, k, pose, time, np.zeros_like(d))
        self.assertFalse(empty['available'].any())
        np.testing.assert_array_equal(values['locked'], empty['locked'])
        facts['tick'][1, 2] += 1
        with self.assertRaises(ValueError):
            mid.midpoint(facts, k, pose, time, d)
