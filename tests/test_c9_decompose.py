import json
import unittest

import numpy as np

from experiments.E4_67C9_motion.decompose import decompose
from experiments.E4_67C9_motion.metrics import evaluate


class TestC9Decompose(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((1, 3, 3, 34))
        self.y = np.full((1, 3, 34), 2, dtype=int)
        self.g = np.ones_like(self.y, dtype=bool)
        self.scenes = ['private-scene']
        self.y[0, :2, 2] = [1, 0]
        self.y[0, :2, 3] = 0

    def result(self):
        out = decompose(self.s, self.y, self.g, self.scenes)
        self.assertNotIn(self.scenes[0], json.dumps(out, allow_nan=False))
        return out

    def test_coordinate_only_can_win_without_content(self):
        self.s[0, 0, :, 2] = 5.
        terms = self.result()['terms']
        self.assertEqual(terms['original']['mean']['primary'], 1.)
        self.assertEqual(terms['G']['mean']['a'], 5.)
        self.assertEqual(terms['T']['counts']['tie'], 1)
        self.assertEqual(terms['T']['scenes']['changed'], 0)
        self.assertEqual(terms['I']['mean']['abs_a'], 0.)
        self.assertIsNone(terms['G']['leave']['primary'])

    def test_content_only_and_global_drift(self):
        self.s[0, :, 0, 2] = 4.
        self.s[0, :, 1, 2] = -3.
        terms = self.result()['terms']
        self.assertEqual(terms['T']['mean']['a'], 7.)
        self.assertEqual(terms['T']['mean']['advantage'], 1.)
        self.assertEqual(terms['G']['mean']['a'], 0.)
        self.assertEqual(terms['I']['mean']['a'], 0.)
        self.s[..., 3] = self.s[..., 2]
        t = self.result()['terms']['T']
        self.assertEqual(t['counts']['tie'], 1)
        self.assertEqual(t['mean']['abs_a_minus_b'], 0.)
        self.assertEqual(t['scenes']['changed'], 1)

    def test_endpoint_disagreement_and_orientation(self):
        self.s[0, :2, :2, 2] = [[6., 2.], [-1., 1.]]
        out = self.result()
        terms = out['terms']
        for key, value in [('original', 5.), ('G', 4.), ('T', 1.), ('I', 3.),
                           ('T_blocked_geometry', 4.), ('T_free_geometry', -2.)]:
            self.assertEqual(terms[key]['mean']['a_minus_b'], value)
        self.assertEqual(terms['T_free_geometry']['mean']['advantage'], -1.)
        # Change storage order only, leaving labels and crossed entries aligned.
        self.s = self.s[:, ::-1, ::-1]
        self.y = self.y[:, ::-1]
        self.assertEqual(self.result(), out)

    def test_primary_matches_diagonal_with_hierarchical_weights(self):
        self.scenes = ['one', 'one', 'two']
        self.s, self.y, self.g = (np.repeat(x, 3, axis=0) for x in (self.s, self.y, self.g))
        self.y[0, :2, 4] = 0
        self.y[0, 2, 2:4] = 0
        self.s[0, :, 0, 2] = 1.
        self.s[0, :, 0, 4] = 3.
        idx = np.arange(3)
        diag = evaluate(self.s[:, idx, idx], self.y, self.g, self.scenes)['main']
        out = self.result()
        self.assertEqual(out['n'], diag['n'])
        original = out['terms']['original']
        self.assertEqual(original['mean']['primary'], diag['rate']['primary'])
        self.assertEqual(original['mean']['primary'], .1875)
        self.assertEqual(original['leave']['primary'], [0., .375])
        self.assertEqual(original['counts']['primary'], 2)
        self.assertEqual(out['terms']['T']['scenes']['positive'], 1)

    def test_invalid_cells_and_empty_panel(self):
        self.g[0, 0, 2] = False
        out = self.result()
        self.assertEqual(out['n']['rectangles'], 0)
        self.assertIsNone(out['terms']['T']['mean']['primary'])
        self.s[0, 0, 1, 3] = np.nan
        with self.assertRaises(ValueError):
            self.result()
        self.s.fill(0.)
        self.s = self.s.astype(np.float32)
        with self.assertRaises(ValueError):
            self.result()
