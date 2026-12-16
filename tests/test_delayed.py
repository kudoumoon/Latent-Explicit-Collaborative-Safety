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

    def test_first_entry(self):
        from wms.spatial import first_entry, EPS, Body, distances
        eye = np.zeros(3)
        axis = [np.array([eye, [1., 0., 0.]])]
        p = np.array([[1., Body.radius - EPS, 0.], [-.5, 0., 0.], [.4, 0., .3]])
        x = first_entry(p, eye, axis, True)
        self.assertTrue(np.isinf(x[:2]).all())
        self.assertAlmostEqual(x[2], .201)
        self.assertTrue(np.isfinite(first_entry(p, eye, axis, False)[0]))
        rng = np.random.default_rng(213)
        cloud = rng.uniform(-1., 1., (2000, 3))
        for surface in (True, False):
            entry = first_entry(cloud, eye, axis, surface)
            for length in (.05, .51, .90):
                d = distances(cloud, axis[0] * length, Body.half)
                expected = d < Body.radius - EPS if surface else d <= Body.radius + 1e-10
                np.testing.assert_array_equal(entry < length if surface else entry <= length, expected)
        with self.assertRaises(ValueError):
            first_entry(p, eye, [np.array([eye, eye])], True)
