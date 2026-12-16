import unittest
import numpy as np

from wms.spatial import Body, EPS, distances, observe, SpatialMemory, Config
from wms.witness import WitnessMemory, boundary_ids, directions
from scripts.memory_replay import packets


class WitnessTests(unittest.TestCase):
    def test_disjoint_witnesses_and_tangency(self):
        eye = np.zeros(3)
        rays = directions([1., 0., 0.])[:1]
        p = np.array([[.35, Body.radius + EPS, 0.], [.95, 0., 0.], [-1., 0., 0.]])
        np.testing.assert_array_equal(boundary_ids(p, eye, rays), [0, 1])
        np.testing.assert_array_equal(boundary_ids(p, eye, rays, contact=False), [1])
        self.assertEqual(len(boundary_ids(p[2:], eye, rays)), 0)
        p[0, 1] = Body.radius - EPS
        np.testing.assert_array_equal(boundary_ids(p, eye, rays, contact=False), [1])

    def test_prefix_states(self):
        eye = np.zeros(3)
        rng = np.random.default_rng(214)
        xyz = rng.uniform(-2., 2., (2000, 3))
        xyz = xyz[np.linalg.norm(xyz[:, :2], axis=1) > .5]
        rays = directions([.6, .8, 0.])
        ids = boundary_ids(xyz, eye, rays)
        self.assertLessEqual(len(ids), 32)
        for d in rays:
            for length in np.linspace(.01, 2., 80):
                gap = distances(xyz, np.array([eye, d*length]), Body.half) - Body.radius
                for mask in (gap < -EPS, gap <= EPS):
                    self.assertEqual(mask.any(), mask[ids].any())

    def test_ray_identity_and_bounded_state(self):
        m, ray = WitnessMemory(), WitnessMemory(arm='ray')
        baseline = SpatialMemory(Config(rank='movement'))
        u = np.array([1., 0., 0.])
        for packet in packets():
            o = observe(packet['frame'], **packet['sensor'])
            eye = o.camera_to_world[:3, 3]
            baseline.update(o, {'movement': [eye, eye + 3*u]}, domain_path=[eye, eye + .9*u])
            ray.update(o, u)
            event, full = m._step(o, u)
            self.assertEqual(ray.snapshot().digest(), baseline.snapshot().digest())
            self.assertLessEqual(event['payload'], 41280)
            self.assertFalse(np.shares_memory(full.surface, m.snapshot().surface))
            self.assertFalse(np.shares_memory(full.free, m.snapshot().free))
            np.testing.assert_array_equal(ray.snapshot().free, m.snapshot().free)
            if packet['actual']:
                for obj in [m, ray, baseline]:
                    obj.commit(**packet['actual'])
        with self.assertRaises(ValueError):
            directions([0., 0., 0.])
        with self.assertRaises(ValueError):
            WitnessMemory(31)

    def test_tight_bound_for_point_subsets(self):
        eye = np.zeros(3)
        rays = directions([1., 0., 0.])
        tangent = 1.5*rays + .2*np.column_stack((-rays[:, 1], rays[:, 0], rays[:, 2]))
        cloud = np.concatenate((tangent, 1.8*rays))
        self.assertEqual(len(boundary_ids(cloud, eye, rays)), 32)
        for i, u in enumerate(rays):
            for offset, length, original, after in [(0, 1.5, 1, 0), (16, 1.8, 2, 1)]:
                gaps = distances(cloud, np.array([eye, length*u]), Body.half) - Body.radius
                code = (gaps <= EPS).astype(int) + (gaps < -EPS).astype(int)
                self.assertEqual(code.max(), original)
                self.assertEqual(np.delete(code, i+offset).max(), after)

    def test_all_arms(self):
        p = next(iter(packets()))
        o = observe(p['frame'], **p['sensor'])
        for arm in ('dual', 'ray', 'inner', 'fan', 'ball', 'fixed'):
            m = WitnessMemory(96, 800, arm=arm)
            self.assertLessEqual(m.update(o, [1., 0., 0.])['payload'], 19520)
