from itertools import combinations
import tempfile
import unittest

import numpy as np

from experiments.E4_67C13_applicability import surface


def hull_distance(face, query):
    """Small independent reference, brute-force convex hull of pairwise differences."""
    if len(query) == 2:
        ends = np.array([[*query, 0.7], [*query, 1.3]])
    else:
        ends = query[None, :]
    vertices = (face[:, None] - ends).reshape(-1, 3)
    # A nearest point in a 3D convex hull needs at most four vertices.
    # Enumerate affine projections and retain those with convex coefficients.
    best = np.inf
    for k in range(1, min(4, len(vertices)) + 1):
        for group in combinations(vertices, k):
            origin = group[0]
            basis = (np.asarray(group)[1:] - origin).T
            weight, *_ = np.linalg.lstsq(basis, -origin, rcond=None)
            if (weight >= 0).all() and weight.sum() <= 1:
                best = min(best, np.linalg.norm(origin + basis @ weight))
    return best


class SurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binary = surface.build(folder.name)

    def test_faces_edges_corners_and_no_radius(self):
        self.assertTrue(self.binary.is_file())
        tri = np.array([[[0., 0., 1.], [2., 0., 1.], [0., 2., 1.]]])
        xy = np.array([[0.2, 0.2], [0., 0.], [1., 1.], [2., 2.], [-3., -4.], [1., -0.2]])
        expected = [0., 0., 0., np.sqrt(2), 5., 0.2]
        np.testing.assert_allclose(surface.distance(tri, xy), expected, atol=1e-14)
        tri[:, :, 2] = 1.6
        np.testing.assert_allclose(surface.distance(tri, xy), np.hypot(expected, 0.3))
        tri[:, :, 2] = 0.3
        np.testing.assert_allclose(surface.distance(tri, xy), np.hypot(expected, 0.4))
        xyz = np.column_stack((xy, np.full(len(xy), 1.0)))
        np.testing.assert_allclose(surface.point_distance(tri, xyz), np.hypot(expected, 0.7))

    def test_axis_parallel_to_wall_and_oblique_edge(self):
        # The projected axis only intersects the wall between the two caps.
        wall = [[[0, -1, 0.9], [0, 1, 0.9], [0, 0, 1.1]]]
        np.testing.assert_allclose(surface.distance(wall, [[0.2, 0], [0, 0]]), [0.2, 0], atol=1e-14)
        # The closest pair lies strictly inside both the axis and a slanted edge.
        face = [[[0, -1, 0], [0, 1, 2], [-2, 0, 1]]]
        np.testing.assert_allclose(surface.distance(face, [[0.01, 0.15]]), [0.01])

    def test_degenerate_faces(self):
        for face in ([[0, 0, 0], [0, 0, 1], [0, 0, 2]],
                     [[0, 0, 0], [0, 0, 2], [0, 0, 2]],
                     [[0, 0, 1]] * 3):
            np.testing.assert_allclose(surface.distance([face], [[0, 0], [3, 4]]), [0., 5.])
            np.testing.assert_allclose(surface.point_distance([face], [[3, 4, 1]]), [5.])

    def test_unsigned_distance_inside_closed_surface(self):
        vertices = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]])
        tetrahedron = vertices[list(combinations(range(4), 3))]
        np.testing.assert_allclose(surface.distance(tetrahedron, [[0.4, 0.5]]), [0.4])
        points = [[0.25, 1.0, 1.0], [-0.25, 1.0, 1.0]]
        np.testing.assert_allclose(surface.point_distance(tetrahedron, points), [0.25, 0.25])

    def test_read_only_queries_close_to_radius(self):
        wall = np.array([[[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]]])
        q = np.array([[0.199 - 1e-10, 0.], [0.199, 0.], [0.199 + 1e-10, 0.]])
        wall.flags.writeable = q.flags.writeable = False
        np.testing.assert_allclose(surface.distance(wall, q), q[:, 0], atol=1e-15, rtol=0)

    def test_hull_reference(self):
        rng = np.random.default_rng(6713)
        for _ in range(24):
            face = rng.standard_normal((3, 3)) + [0, 0, 1]
            for dims, function in ((2, surface.distance), (3, surface.point_distance)):
                queries = rng.standard_normal((5, dims))
                ref = [hull_distance(face, q) for q in queries]
                np.testing.assert_allclose(function([face], queries), ref, atol=1e-12, rtol=1e-12)

    def test_bvh_matches_exhaustive_search_and_permutations(self):
        rng = np.random.default_rng(2167)
        centers = rng.uniform(-3., 3., (137, 1, 3))
        faces = centers + 0.3 * rng.standard_normal((137, 3, 3))
        for dims, function in ((2, surface.distance), (3, surface.point_distance)):
            queries = rng.standard_normal((64, dims))
            ref = np.min([function([t], queries) for t in faces], axis=0)
            actual = function(faces, queries)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_array_equal(actual, ref)
            rev = function(faces[::-1, ::-1], queries[::-1])
            np.testing.assert_allclose(rev, ref[::-1], atol=1e-12, rtol=1e-12)

    def test_invalid_inputs_and_empty_query(self):
        faces = np.ones((1, 3, 3))
        self.assertEqual(surface.distance(faces, np.empty((0, 2))).shape, (0,))
        for tri in (faces[:0], faces[0], faces * np.nan, faces.astype(complex)):
            with self.assertRaises(ValueError):
                surface.distance(tri, [[0., 0.]])
        for q in ([0., 0.], [[0., np.inf]], [[0., 0., 1.]]):
            with self.assertRaises(ValueError):
                surface.distance(faces, q)
        with self.assertRaises(ValueError):
            surface.point_distance(faces, [[0, 0]])
        with self.assertRaises(FloatingPointError):
            surface.distance(faces, [[1e200, 0.]])
