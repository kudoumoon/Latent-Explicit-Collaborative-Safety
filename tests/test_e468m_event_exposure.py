import unittest
import numpy as np
from unittest.mock import patch
from experiments.E4_68M_relations import event_exposure as ee


class ExposureTest(unittest.TestCase):
    def test_preserves_weak_points(self):
        point, movement = np.zeros((3, 3)), np.zeros((2, 3))
        with patch.object(ee.ig.ev.mg, 'clearance',
                          return_value=np.full((2, 4, 2), .699)):
            z = ee.exposure(point, movement, np.zeros((3, 3, 3)), np.array([1., .3, .2]),
                            np.array([True, False, True]))
        self.assertTrue((z[1] == 0.).all())
        self.assertTrue(((z[0] > 0.) & (z[0] < 1.e-14)).all())
        np.testing.assert_allclose(z[2]/z[0], .2)
