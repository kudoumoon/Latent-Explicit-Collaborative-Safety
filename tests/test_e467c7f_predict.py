import unittest
import numpy as np

from experiments.E4_67C7F_relations import predict as p


class Responses(unittest.TestCase):
    def test_training_exclusion(self):
        a = np.linspace(-2., 2., 34)
        m = np.column_stack((np.cos(a), np.sin(a)))
        m[1] = 0.
        m[6] = .87*m[p.HELD[0]]
        m[7] = m[p.HELD[2]]
        chosen = p.training_moves(m)
        self.assertFalse(chosen[[0, 1, 6, 7, *p.HELD]].any())
        self.assertTrue(chosen[8])

    def test_response_and_null(self):
        q = np.array([[[1., 0.], [1., 0.], [0., 0.]], [[0., 1.]]*3])
        y = np.array([[1., 0., 0.], [0., 0., 0.]])
        t, rep = p.targets(q, y)
        np.testing.assert_allclose(t, [[1/2.1, 0], [0., 0.]])
        self.assertEqual(rep['legal'], 5)
        y[0, 2] = 1.
        with self.assertRaises(ValueError):
            p.targets(q, y)

    def test_rays_and_absent_link(self):
        k = np.diag([320., 320., 1.])
        poses = np.tile(np.eye(4), (3, 1, 1))
        j = np.arange(1170)
        g = np.column_stack(((j % 26*32+15.5)/320, (j % 390//26*32+15.5)/320,
                             np.ones(len(j))))
        b = p.links(g, poses, k)
        np.testing.assert_array_equal(b, np.repeat(((j+390) % 1170)[:, None], 2, 1))
        poses[1, 0, 3] = 99.
        self.assertTrue((p.links(g, poses, k)[:390] == -1).all())
        a = p.neighbor(np.array([[1.], [3.]]), np.array([[-1, -1], [0, -1]]))
        np.testing.assert_array_equal(a, [[0.], [1.]])

    def test_local_independent_of_other_actions(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(12, 80))
        q = rng.integers(0, 5, size=(34, 12, 80))
        q[1] = 0
        moves = rng.normal(size=(34, 2))
        f = p.predict_field(x, q)
        mask = q.any(2)
        loc, peak = p.locate(f, mask)
        stats = p.summarize(f, mask, moves)
        self.assertEqual(loc[1], -1)
        self.assertTrue(np.isnan(peak[1]))
        q[3:] = 0
        after = p.summarize(p.predict_field(x, q), q.any(2), moves)
        np.testing.assert_array_equal(stats[:3], after[:3])

    def test_center_cancels_excluded_anchor(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(20, 11))
        use = np.arange(7) < 4
        d = {'a': {'rows': np.ones(20, bool)}}
        z = []
        anchors = x[:7].copy()
        for _ in range(2):
            mu = anchors.mean(0)
            v = (x-mu) @ (anchors-mu).T / ((anchors-mu)**2).sum(1).mean()
            z.append(p.streams({'a': {'v': v}}, use, d, ['a'], np.full(20, .05), {})['v']['a'])
            anchors[4:] += rng.normal(size=(3, 11))
        np.testing.assert_allclose(*z, atol=1e-12, rtol=1e-12)

    def test_risk(self):
        rng = np.random.default_rng(32)
        x = rng.normal(size=(60, 7))
        b = p.calibrate(x, x[:, 0] > 0., np.full(60, 1/60))
        self.assertGreater(b[0], 0.)
        np.testing.assert_allclose(p.probability(np.array([-900., 0., 900.])), [0., .5, 1.])

    def test_group_isolation(self):
        with self.assertRaisesRegex(ValueError, 'group leakage'):
            p.fit_fold({}, {'x': {'group': 1}, 'y': {'group': 1}}, ['x'], ['y'], [], False)
