import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_68G_relations import motion as m


class Motion(unittest.TestCase):
    def test_same_time_and_stationary(self):
        x = np.array([[1., 0.], [2., 0.]])
        u = np.array([[-2., 0.], [0., 0.]])
        v = np.array([[-1., 0.], [0., 0.]])
        result = m.simultaneous(x, u, v, np.array([[0., 0.], [1., 0.]]))
        # Ray 0 can individually reach 0 at t=1/2 and t=1. Common optimum t=2/3.
        np.testing.assert_allclose(result, [[1/3, 2.], [1/5, 1.]])

    def test_vectorized_against_dense_time_grid(self):
        rng = np.random.default_rng(6801)
        x, u, v, a = rng.normal(size=(4, 5, 2))
        t = np.linspace(0., 1., 20001)[:, None, None]
        actual = m.simultaneous(x, u, v, a)
        for i, action in enumerate(a):
            samples = [np.linalg.norm(x+t*(velocity-action), axis=-1) for velocity in (u, v)]
            reference = np.maximum(*samples).min(0)
            self.assertTrue((actual[i] <= reference+1.e-12).all())
            np.testing.assert_allclose(actual[i], reference, rtol=0., atol=2.e-4)

    def test_forward_reverse_and_unavailable(self):
        z = np.array([[1.6, .2, 0.], [1.4, 0., .8], [1.2, 1.3, 0.]])
        ray = np.tile([1., 0.], (3, 1))
        actions = np.array([[1., 0.]])
        d = m.distances(z, ray, actions)
        np.testing.assert_allclose(d[:, 0, 0], [.2, 0., 1.], atol=1.e-12)
        self.assertTrue(np.isinf(d[1:, :, 1:]).all())
        out = m.reduce_rays(d[:, :, 1:], np.zeros((1, 2), bool))
        self.assertEqual(out['triplets'], 0)
        np.testing.assert_array_equal(out['static'], out['forward'])
        with self.assertRaises(ValueError):
            m.reduce_rays(d[:, :, 2:], np.zeros((1, 1), bool))

    def test_paid_has_only_purchased_addresses_and_local_refutation(self):
        center = np.full((3, 1560), 4.)
        center[0, 0] = .8
        k = np.array([[320., 0., 6.], [0., 320., 6.], [0., 0., 1.]])
        basis = np.array([[1., 0., 0.], [0., 0., 1.]]).T
        a = np.array([[0., 1.], [0., 0.]])
        seen = []

        def buy(p):
            seen.append(p)
            z = np.full((3, 12, 12), 4.)
            z[:, 6, 6] = center[:, p]
            if p == 0:
                z[:, 2, 2] = .8
            return z

        patches = np.array([0, 30, 1500, 9])
        extra, exclude = m.paid(patches, buy, center, k, basis, a)
        self.assertEqual(seen, patches.tolist())
        self.assertEqual(extra.shape, (3, 2, 4*143))
        self.assertEqual(exclude.sum(), 1)
        self.assertTrue(exclude[0, 0])
        c = np.full((3, 2, 1560), 4.)
        result = m.reduce_rays(np.concatenate((c, extra), -1), exclude)
        np.testing.assert_array_equal(result['refuted'], [True, False])
        np.testing.assert_array_equal(result['other_static'], [True, False])

    def test_threshold_and_seed_order(self):
        p = np.array([[[.2, .5, .3]], [[.6, .4, .2]], [[.3, .2, .1]]])
        gain = np.array([[1., 0., 0.]])
        after = m.corrected(p, gain)
        np.testing.assert_array_equal(after[:3, :, 1:], p[:, :, 1:])
        np.testing.assert_array_equal(after[-1], after[:3].mean(0).astype(np.float32))
        self.assertNotEqual(after[-1, 0, 0], m.corrected(p.mean(0, keepdims=True), gain)[0, 0, 0])
        with self.assertRaises(ValueError):
            m.corrected(p, -gain)
        result = m.changes(np.array([.4, .5, .6]), np.array([.5, .49, .61]),
                           {'all': np.ones(3, bool)})['all']
        self.assertEqual(result, dict(n=3, low=1, gained=1, lost=1, alerted=2))

    def test_ticket_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'tickets.csv'
            with path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(('method', 'h', 'rank', 'd', 'patch'))
                for method in m.METHODS:
                    writer.writerows((method, h, rank+1, d, rank) for h, rank, d in np.ndindex(39, 4, 34))
            self.assertEqual(m.ticket_ids(path)['geometry'].shape, (39, 4))
            with path.open('a') as stream:
                stream.write('update,0,1,0,0\n')
            with self.assertRaises(ValueError):
                m.ticket_ids(path)

    def test_paid_difference_null_and_nonzero(self):
        y = np.array([[True, False], [True, False], [True, False]])
        raw, forward = np.full(y.shape, .4), np.full(y.shape, .6)
        masks = {'BLOCK': y, 'FREE': ~y}
        null = m.differences(raw, forward, raw, forward, y, masks)
        self.assertEqual(null['brier'], 0.)
        self.assertEqual(null['alerts'], {'BLOCK': 0, 'FREE': 0})
        update = m.differences(raw, raw, raw, np.where(y, forward, raw), y, masks)
        self.assertLess(update['brier'], 0.)
        self.assertEqual(update['alerts'], {'BLOCK': 3, 'FREE': 0})
