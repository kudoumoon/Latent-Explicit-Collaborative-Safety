import unittest

import numpy as np

from wms.review_certificate import Raster, ReviewBook
from experiments.E4_67C21_review.dynamic import spread, THETA


class Dynamic(unittest.TestCase):
    def test_non_nearest(self):
        centers = np.array([[0., 1.], [0., 1.5], [0., .001], [.08, -2.]])
        rays = Raster.build(centers, np.array([0., .002]), .004)
        self.assertTrue(rays.possible(np.zeros(2)).all())
        np.testing.assert_array_equal(rays.possible(np.array([.5, 1.1])),
                                      [False, True, False, True])
        self.assertTrue(rays.possible(np.array([.5, 0.]))[0])

    def test_segment_geometry(self):
        phi = np.linspace(-1.2, 1.2, 39)
        rng = np.random.default_rng(21)
        pts = rng.uniform(-1., 1., (1000, 2))
        rays = Raster.build(pts, phi, .015)
        u = np.stack([np.sin(phi), np.cos(phi)], -1)
        for n in (13, 30, 39):
            d = np.zeros(len(phi))
            d[:n] = rng.uniform(.1, 1.1, n)
            q = np.clip(pts @ u[:n].T, 0., d[:n])
            dist = np.linalg.norm(pts[:, None, :]-q[..., None]*u[:n], axis=2)
            np.testing.assert_array_equal(rays.possible(d),
                                          (pts[:, 1] <= 0.) | (dist.min(1) >= .015))

    def test_repeat_and_conflict(self):
        book = ReviewBook((1,), 1.)
        pair = np.array([[.5], [-1.]])
        book.write(0, 0., 0., pair)
        book.write(1, 0., .4, pair)
        self.assertEqual(book.read(.41)[1][0, 0], 0)
        self.assertEqual(book.read(.50)[0][0], 'UNKNOWN')
        with self.assertRaises(ValueError):
            book.write(2, .41, .41, pair[::-1])
        with self.assertRaises(ValueError):
            book.write(1, .41, .41, pair)
        book.write(2, .43, .43, pair)
        self.assertEqual(book.read(.50)[0][0], 'REJECT')
        self.assertEqual(book.read(.50)[1][0, 0], 2)

    def test_fixed_geometry(self):
        cols = spread(416)
        self.assertEqual(len(set(cols)), 416)
        self.assertTrue({THETA.argmin(), THETA.argmax()}.issubset(cols))
