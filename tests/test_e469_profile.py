import unittest

import numpy as np

from experiments.E4_69_system.profile import Profile, features, MODES


class Profiles(unittest.TestCase):
    def setUp(self):
        self.path = np.linspace([0., 0., 0.], [0., 0., 1.], 13)
        self.clock = np.arange(13)/12
        self.z = np.ones((49, 30, 52))

    def bank(self):
        return Profile(self.z, np.array([[320.,0.,311.5],[0.,320.,179.5],[0.,0.,1.]]),
                       np.tile(np.eye(4), (49,1,1)), np.array([0.,-1.,0.]), np.arange(49)/24)

    def test_time_and_profile(self):
        a = self.bank().read(self.path, self.clock)
        self.z[0] *= 1.5
        b = self.bank().read(self.path, self.clock)
        for m in MODES[:2]:
            np.testing.assert_array_equal(features(a,m), features(b,m))
        self.assertFalse(np.array_equal(features(a,'directed'), features(b,'directed')))

    def test_path_speed_and_order(self):
        b = self.bank()
        first = b.read(self.path, self.clock)
        other = b.read(self.path**2, self.clock)
        self.assertFalse(np.array_equal(features(first,'action'), features(other,'action')))
        np.testing.assert_array_equal(first[1], b.read(self.path, self.clock)[1])

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            self.bank().read(self.path, self.clock[::-1])
