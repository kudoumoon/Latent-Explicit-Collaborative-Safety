from pathlib import Path
import sys
import unittest

import numpy as np

from wms.spatial import SURF

sys.path.append(str(Path(__file__).resolve().parents[1] / 'E4 v1'))
try:
    from experiments.E4_37_ray_support import run
finally:
    sys.path.pop()


class RereadTests(unittest.TestCase):
    def test_choose_time_and_order(self):
        values = np.zeros(5, dtype=SURF)
        values['p'] = [(1.4, 1., 1.), (1.4, 1., 1.2), (1.4, 1., 1.),
                       (1.4, 1., 1.1), (0., 1., 1.)]
        values['t'] = [3, 3, 4, 8, 2]
        self.assertEqual(run.choose(values, .46), [3, 8])
        self.assertEqual(run.choose(values[::-1], .46), [3, 8])
        self.assertEqual(run.choose(values, -.46), [])

    def test_continuous_wall_check(self):
        room = run.b.Room(.72, .49, 1.9, 2., 2.5, 1)
        xyz = np.array([[.72, .34, 1.], [.72, .6, 1.], [-.72, .34, 1.], [.8, .34, 1.]])
        np.testing.assert_array_equal(run.first_surface(xyz, room, 1, .46, True),
                                      [True, False, False, False])
        self.assertFalse(run.first_surface(xyz, room, 1, .46, False).any())

    def test_empty_coverage_and_provenance(self):
        rows = np.zeros(2, dtype=SURF)
        rows['p'] = [(0, 1., 1.), (.05, 1., 1.)]
        result = run.collect([], rows, [], -.46, False)
        self.assertEqual(result['projected'], [])
        w = np.ones(1560, dtype=int)
        stats, hits = run.count(result, rows, None, 1, -.46, False, w)
        self.assertEqual(hits, [])
        self.assertIsNone(stats['verified'])
        self.assertFalse(stats['nominal']['enough'])
        with self.assertRaises(ValueError):
            run.count(dict(result, trace='drift'), rows, None, 1, -.46, False, w)

    def test_rays_match_original_sampling(self):
        history = run.frames(99903, 'L')
        surface = run.sensor(history, 3)
        self.assertEqual(len(surface), 4800)
        result = run.collect(history, surface, [3, 8], -.46, False)
        self.assertEqual(result['points'], 9600)
        self.assertEqual(result['bytes'], 76800)
        bank = np.concatenate([run.sensor(history, t) for t in range(13)])
        stats, _ = run.count(result, bank, run.b._room(99903, 'L'), -1, -.46, True,
                             np.ones(1560, dtype=int))
        self.assertLessEqual(stats['verified']['covered'], stats['nominal']['covered'])
