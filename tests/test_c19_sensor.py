import unittest

import numpy as np

from experiments.E4_67C19_validity import sensor


class SensorTest(unittest.TestCase):
    def test_intersections(self):
        w, _ = sensor.panel.setup(0)
        for angle, width in [(0, 832), (-20, 416), (20, 416)]:
            xyz, _ = sensor.render(w, angle, width)
            self.assertEqual(xyz.shape, (width, 3))
            self.assertTrue(np.isfinite(xyz).all())
