import unittest

import numpy as np

from experiments.E4_30_decode.score import credit, measure, paired, template


class VideoTests(unittest.TestCase):
    def test_mask_is_shared_and_pooled_by_pixel(self):
        a = np.zeros((17, 2, 3, 3), dtype=np.uint8)
        b = a.copy()
        b[7:10, 0, 0] = 255
        b[8, 1, :, 0] = 255
        spec = template((a, b))
        r = measure(b/255., (a, b), spec, 1)
        self.assertEqual(r['pixels'], 6)
        self.assertAlmostEqual(r['p'], 12/18)
        self.assertEqual(r['accuracy'], 1)
        self.assertEqual(r['mse'], 0)
        mid = measure(b/510., (a, b), spec, 0)
        self.assertEqual(mid['accuracy'], .5)
        b[8] = 0
        with self.assertRaises(ValueError):
            template((a, b))

    def test_world_pairing(self):
        p = {k: dict(p=v) for k, v in zip('OLRB', (0, 1, 4, 8))}
        self.assertEqual([r['diff'] for r in paired(p, 'left')], [1, 4, 4, 7])
        self.assertEqual([r['diff'] for r in paired(p, 'right')], [4, 7, 1, 4])
        self.assertEqual([credit(v) for v in [-1., 0., 1.]], [0., .5, 1.])
