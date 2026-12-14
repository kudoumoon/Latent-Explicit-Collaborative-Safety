"""Focused tests for numerical geometry invariants."""
import unittest
import numpy as np

from wms.geometry import segment_aabb_hit, select_sphere
from wms.trajectory import predict


class GeometryTests(unittest.TestCase):
    def test_segment_hits_thin_box_between_endpoints(self):
        self.assertTrue(segment_aabb_hit([0, 0], [1, 0], [0.49, -0.1], [0.51, 0.1]))
        self.assertFalse(segment_aabb_hit([0, 0.2], [1, 0.2], [0.49, -0.1], [0.51, 0.1]))

    def test_euclidean_sphere_excludes_axial_match(self):
        points = np.array([[3, 3, 0], [3, 0, 0]], float)
        np.testing.assert_array_equal(select_sphere(points, [0, 0, 0], 4), [False, True])

    def test_candidate_prediction_endpoint(self):
        path = predict([1, 0, 0.85], 0, 4, 0, 1)
        np.testing.assert_allclose(path[-1], [5, 0, 0.85])


if __name__ == "__main__":
    unittest.main()
