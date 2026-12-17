import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_02_limits import run as d


class LimitTests(unittest.TestCase):
    def test_cone_and_intersection(self):
        self.assertAlmostEqual(d.cone_gap(), .119)
        for side in [-1, 1]:
            dx, _, _ = d.scene._rays(832, 480)
            self.assertTrue(all(d.hits(dx, y, side) == 0 for y in d.scene.Y))
            self.assertGreater(d.hits(dx, -1., side), 0)
            self.assertEqual(d.changed_truth(.1, side, side)['state'], 'PENETRATION')
            self.assertEqual(d.changed_truth(.1, side, -side)['state'], 'FREE')

    def test_mirror(self):
        x = np.zeros((13, 3, 6, 8), dtype=np.float32)
        x[2, 1, :, :4] = 1
        np.testing.assert_allclose(d.mirror(x[:, :, :, ::-1]), -d.mirror(x))
        self.assertGreater(d.mirror(x)[1], 0)
        rows = np.array([[d.mirror(x*0), d.mirror(x), d.mirror(-x)]]*3)
        pred = d.cheap_predict(rows)
        self.assertEqual(d.counts(pred)['correct'], 9)
        self.assertEqual(d.counts(pred)['false_flags'], 0)
        self.assertEqual(d.counts(pred)['penetration_flags'], 6)
        self.assertTrue((d.cheap_predict(rows*0) == 0).all())

    @patch.object(d.audit, 'SEEDS', (101,))
    def test_identical_inputs(self):
        case = d.scene.explicit(101, 'O')
        case.update(world='O', seed=101)
        digest = d.sha256(d.scene.render(101, 'O').tobytes()).hexdigest()
        rows = d.twins(case, digest)
        result = d.bounds(rows)
        self.assertEqual(result['n'], 6)
        self.assertEqual(result['min_binary_errors'], 2)
        self.assertEqual(result['max_passes_without_miss'], 0)
        with self.assertRaises(ValueError):
            d.bounds(rows[:-1])
