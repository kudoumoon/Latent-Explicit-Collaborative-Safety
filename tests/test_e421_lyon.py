from collections import Counter
import unittest

import numpy as np

from experiments.E4_21_lyon import audit, geometry as g


class TestGeometry(unittest.TestCase):
    def test_wedge(self):
        cases = np.array([[[1., 2.], [1., -2.]], [[-1., -1.], [-1., 1.]],
                          [[1., 1.], [0., 1.]], [[0., 2.], [0., 1.]]])
        np.testing.assert_allclose(g.cone(cases), [0., 1., 0., .5**.5], atol=1e-12)
        self.assertTrue(np.all(g.cone(cases, 65.) <= g.cone(cases)+1e-12))
        np.testing.assert_allclose(g.cone(cases[:, ::-1]), g.cone(cases))
        np.testing.assert_allclose(g.local(np.array([0., 1.]), np.pi/2), [1., 0.], atol=1e-12)

    def test_touch(self):
        for path, expected in [
                ([[1., 0.], [-1., 0.]], .03),
                ([[1., .4], [-1., .4], [0., 0.]], .05),
                ([[1., 0.], [1., 0.], [.4, 0.]], .2)]:
            short, t = g.to_contact(np.array(path))
            self.assertAlmostEqual(t, expected)
            self.assertAlmostEqual(g.distance(short), .4)

    def test_gaps_clock(self):
        tracks = {p: {t: (0., 0., 0.) for t in range(-10, 11)} for p in range(4)}
        del tracks[0][-3]
        del tracks[1][8]
        counts = Counter()
        pairs = list(audit.enumerate_pairs(tracks, {0: list(tracks)}, counts))
        self.assertEqual((counts['all'], counts['no_history'], counts['no_future']), (12, 6, 2))
        self.assertEqual(len(pairs), 4)

    def test_forecast(self):
        # Exact centre at +0.5 lies on the left path after one second of extrapolation.
        old = np.array([[2., .35], [1.5, .35]])
        s, v = g.forecast(np.stack([old, old, old]), np.array([[1, 1], [1, 0], [0, 1]], bool))
        self.assertEqual(v[0, 0], 'P')
        self.assertEqual(s[0, 0], 'F')
        self.assertTrue((v[1:] == 'U').all())

    def test_tight_bound(self):
        row = dict(d=[.2995, .9], history=1., old=[1., 1.], narrow=[1., 1.],
                   cone=[.2995, .8], wide=[.2995, .8])
        self.assertAlmostEqual(audit.margins(row)[1], .0995)
        np.testing.assert_array_equal(g.state(np.array([.398, .399, .401, .402])), list('PCCF'))

    def test_sweep_against_dense(self):
        p = np.random.default_rng(421).normal(size=(80, 2, 2))
        t = np.linspace(0., 1., 5001)[None, :, None]
        z = p[:, :1]*(1-t)+p[:, 1:]*t
        for angle in (45., 65.):
            approx = g.point_cone(z, angle).min(1)
            gap = approx-g.cone(p, angle)
            self.assertTrue((gap >= -1.e-12).all())
            self.assertTrue((gap <= g.norm(p[:, 1]-p[:, 0])/10000.+1.e-12).all())
