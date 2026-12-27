import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C15_sources import extent as e


class ExtentTest(unittest.TestCase):
    def test_affine_ranks_and_caps(self):
        q = np.array([[0., 0.], [.3, .4]])
        for z, expected in ((1.5, .2), (.4, .3), (1.1, 0.)):
            p = np.array([[0., 0., z]]*3)
            d, rank = e.hull_distance(p, q)
            self.assertEqual(rank, 0)
            np.testing.assert_allclose(d, [expected, np.hypot(.5, expected)], atol=1.e-14)
        line = np.array([[-1., 0., 1.], [2., 0., 1.], [0., 0., 1.]])
        d, rank = e.hull_distance(line, q)
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(d, [0., .4], atol=1.e-14)
        flat = np.array(list(itertools.product((-1., 1.), (-.3, .3), (1.5,))))
        d, rank = e.hull_distance(flat, q)
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(d, [.2, np.hypot(.2, .1)], atol=1.e-14)
        np.testing.assert_allclose(d, e.box_distance(flat, q))
        with self.assertRaises(ValueError):
            e.hull_distance(np.empty((0, 3)), q)

    def test_solid_not_only_faces(self):
        cube = np.array(list(itertools.product((-1., 1.), (-1., 1.), (0., 2.))))
        q = np.array([[0., 0.], [1.4, 1.3], [1., 0.]])
        for p in (cube, cube[::-1], np.repeat(cube, 2, 0)):
            d, rank = e.hull_distance(p, q)
            self.assertEqual(rank, 3)
            np.testing.assert_allclose(d, [0., .5, 0.], atol=1.e-14)
            np.testing.assert_allclose(d, e.box_distance(p, q), atol=1.e-14)
        thin = cube.copy()
        thin[:, 2] = 1.+thin[:, 2]*1.e-8
        d, rank = e.hull_distance(thin, q)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(d, [0., .5, 0.], atol=1.e-14)

    def test_false_fills_and_wrong_time(self):
        points = np.array([[-.5, -.5, 1.], [.5, .5, 1.]])
        axes = np.zeros((3, 121, 2))
        axes[1] = [.5, -.5]
        axes[2, 1:] = [2., 0.]
        gap = np.full(axes.shape[:2], .5)
        gap[2, -1] = -.01
        nodes, proof = e.measured(points, np.zeros(2), axes, gap+.2)
        self.assertFalse(proof.any())
        _, lo, values, same = e.extent(points, nodes, axes, gap)
        self.assertTrue((lo > .199).all())
        np.testing.assert_array_equal(values < .199,
                                      [[0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 1, 1]])
        self.assertFalse(same.any())

    def test_triangle_bounds_and_guard(self):
        p = np.array([[0., 0., 1.]])
        axes = np.zeros((4, 121, 2))
        axes[:, :, 0] = np.array([.188, .189, .199, .21])[:, None]
        nodes, proof = e.measured(p, np.array([.01]), axes, np.zeros((4, 121)))
        np.testing.assert_array_equal(proof[:, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(nodes[:, 0, 2]+e.o.TOL < e.LIMIT, [1, 1, 0, 0])
        np.testing.assert_allclose(nodes[:, 0, 0], axes[:, 0, 0]-.01)
        with self.assertRaisesRegex(ValueError, 'same-node'):
            e.measured(p, np.array([0.]), axes, np.ones((4, 121)))
        empty, bits = e.measured(p[:0], np.empty(0), axes, np.zeros((4, 121)))
        self.assertTrue(np.isinf(empty).all())
        self.assertEqual(bits.shape, (4, 0))

    def test_role_strata_keep_denominators_and_wrong_actor(self):
        label = np.array([['BLOCK']*7+['FREE', 'CONTACT']])
        gap = np.ones((1, 2, 9, 121))
        gap[0, 0, :5, 1] = -.01
        gap[0, 1, 5, 1] = -.01
        rank = np.array([[[1, -1]]*3])
        v = np.full((1, 3, 2, 9, 4), np.inf)
        v[:, :, 0] = .4
        v[:, :, 0, 0] = .15
        v[:, :, 0, 1:3, 2:] = .1
        v[:, :, 0, 5:8, 2:] = .15
        v[:, :, 0, 8, 3] = .15
        lower = v[..., 1].copy()
        lower[:, :, 0, 2] = .198
        data = dict(label=label, kinds=np.array([[1, 1]]), rank=rank, gap=gap, value=v, lower=lower,
                    coincident=(v < .199) & (gap.min(-1)[:, None, ..., None] < -.001),
                    group=np.array(['a']), scene=np.array(['s']), role=np.array([[-1]]),
                    distance=np.full((1, 2, 1), np.inf), valid=np.ones((1, 1), bool),
                    gate=np.ones_like(label, bool), absent=np.ones_like(label, bool))
        result = e.summarize(data)['windows']['old']
        by_role, by_label = result['same_role'], result['by_label']
        self.assertEqual(by_role['all']['hits']['hull'], 3)
        self.assertEqual(by_role['all']['only_other_role']['hull'], 2)
        self.assertEqual(by_role['partial']['scope']['n'], 4)
        self.assertEqual(by_role['excluded']['scope']['n'], 3)
        self.assertEqual(by_role['unresolved']['scope']['n'], 1)
        self.assertEqual(by_role['no_proxy']['scope']['n'], 1)
        self.assertEqual(by_role['no_crossing']['scope']['n'], 1)
        self.assertEqual(by_label['BLOCK']['hits']['hull'], 5)
        self.assertEqual(by_label['CONTACT']['hits']['box'], 1)
        self.assertEqual(by_label['FREE']['hull_without_point']['n'], 1)

    def test_synthetic_history_and_corrupt_bit(self):
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            (base/'models').mkdir()
            tri = np.array([[[-1., 0., 0.], [1., 0., 0.], [0., 0., 2.]]])
            np.save(base/'models/plane.npy', tri)
            spec = dict(kind='rigid', asset='plane', n_tri=1, size=[2., 0., 2.], radius=1.)
            model = e.o.mesh(base, spec)[2]
            plan = dict(base_law='curved_arc', p0=[0., 1.], v0=.1, theta0=0.,
                        arms_param={'A': 0.}, actor1=spec, actor2=None, actor2_cfg=None)
            cfg = dict(mech='curved_arc', p0=[0., 1.], v0=.1, theta0=0., param=0.)
            depth = np.zeros((49, 360, 624), np.float32)
            depth[[0, 48], 186, 318] = 1.
            x = dict(K_rgb=np.array([[100., 0., 318.], [0., 100., 186.], [0., 0., 1.]]),
                     camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24,
                     actions_m=np.array([[0., 0., 1.], [0., 0., 0.]]), depth_m=depth)
            raw, valid, time = e.h.sample(x)
            xyz = np.c_[raw[:, 0], raw[:, 2], 1.-raw[:, 1]]
            a = x['actions_m'][:, [0, 2]]
            centre, heading, _ = e.o.pose(cfg, 'scheduled', 1.)
            axes = e.o.rotate(a[:, None]*e.o.T[:, None]-centre, -heading)
            gap = e.h.surface.distance(tri, axes.reshape(-1, 2)).reshape(2, 121)-.2
            d, proof = e.h.verify(tri, 1., cfg, a, xyz, valid, time, gap)
            ref = dict(valid=valid, role=np.where(valid, 0, -1), kinds=[1, 0],
                       distance=np.stack((d, np.full_like(d, np.inf))),
                       gap=np.stack((gap.min(1), np.full(2, np.inf))),
                       targets=e.targets.displacements(xyz[:, :2], time, cfg, 1.),
                       proof=np.packbits(proof, axis=-1))
            result = e.history(x, plan, 'A', base, [model], ref)
            np.testing.assert_array_equal(result['rank'], [[0, -1], [0, -1], [1, -1]])
            np.testing.assert_array_equal(result['value'][:, 0, :, 0] < .199, [[0, 0], [1, 0], [1, 0]])
            ref['proof'][0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, 'per-address'):
                e.history(x, plan, 'A', base, [model], ref)
