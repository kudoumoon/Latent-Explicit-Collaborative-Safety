import unittest
import numpy as np
from scripts.memory_replay import packets
from wms.spatial import SpatialMemory, equal_volume_radius, observe


class DelayedTests(unittest.TestCase):
    def test_volume(self):
        for length in (0., .1, .9):
            r = equal_volume_radius(2.25, length)
            self.assertAlmostEqual(4 * r**3 + 3 * length * r**2, 4 * 2.25**3)

    def test_no_implicit_sweep(self):
        packet = next(iter(packets()))
        o = observe(packet['frame'], **packet['sensor'])
        eye = o.camera_to_world[:3, 3]
        left, right = SpatialMemory(), SpatialMemory()
        left.update(o)
        right.update(o, domain_path=[eye, eye])
        self.assertEqual(left.snapshot().digest(), right.snapshot().digest())
        with self.assertRaises(ValueError):
            SpatialMemory().update(o, domain_path=[eye, eye, eye])
        with self.assertRaises(ValueError):
            SpatialMemory().update(o, domain_path=[eye, eye + [2., 0., 0.]])
