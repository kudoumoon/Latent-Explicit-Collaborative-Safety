import unittest
import numpy as np

from experiments.E4_67C5_value.panel import setup, changed, scene, EVENTS


class Design(unittest.TestCase):
    def test_motion(self):
        for group in range(24):
            w = setup(group)
            np.testing.assert_array_equal(w.poses[4], w.poses[8])
            for side in (0, 1):
                v = changed(w, f'move{side}')
                np.testing.assert_array_equal(v.centers[1-side], w.centers[1-side])
                self.assertAlmostEqual(np.linalg.norm(v.centers[side]-w.centers[side]), .14)
                self.assertEqual(scene.truth(changed(w, f'remove{side}'), side, .8), 'FREE')
                self.assertEqual(scene.truth(w, side, .8), 'PENETRATION')
        self.assertEqual(len(EVENTS), 7)
