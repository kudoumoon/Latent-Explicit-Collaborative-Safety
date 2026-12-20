from pathlib import Path
import sys
import unittest

import numpy as np

from wms.revisit_support import project, support

sys.path.append(str(Path(__file__).resolve().parents[1] / 'E4 v1'))
try:
    from experiments.E4_33_support.run import coverage
finally:
    sys.path.pop()


class SupportTests(unittest.TestCase):
    def test_outside_only_and_neighbor_deduplication(self):
        # At x=.46, the first two history points land at pixels 816 and 807.
        xyz = np.array([[1.4, 1., 1.], [1.378, 1., 1.], [1.378, 1., 1.],
                        [1.6, 1.22, 1.], [0., 1., 1.], [1.4, -1., 1.]])
        origin = np.array([4, 1565, 1565, 12, 13, 14])
        self.assertEqual(support(xyz, origin, 0.), [])
        rows = support(xyz, origin, .46)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['tokens'] for r in rows], [[4, 1565], [4, 1565]])
        self.assertEqual([r['direct'] for r in rows], [[1565], [4]])
        self.assertEqual(rows[0]['times'], [0, 1])

    def test_half_open_image(self):
        points = np.array([[-.975, 1., 1.], [.975, 1., 1.], [0., 0., 1.]])
        np.testing.assert_array_equal(project(points, 0)[0], [True, False, False])
        with self.assertRaises(ValueError):
            project(np.full((1, 3), np.inf), 0.)

    def test_unmatched_pixels_stay_in_denominator(self):
        cells = [dict(cell=i, tokens=[2, 3], direct=[2], times=[0]) for i in (0, 1)]
        case = dict(seed=0, world='L', side='left', cells=[[], cells, [], []])
        weight = np.zeros(1560, dtype=int)
        weight[:3] = [5, 5, 90]
        scores = coverage(case, weight)
        self.assertTrue(scores['tokens']['enough'])
        self.assertEqual(scores['tokens']['zero'], 90)
        self.assertEqual(scores['direct']['fraction'], 0)
        weight[2] += 1
        self.assertFalse(coverage(case, weight)['tokens']['enough'])
