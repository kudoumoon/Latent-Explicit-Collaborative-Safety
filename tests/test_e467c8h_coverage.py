import json
import unittest

import numpy as np

from experiments.E4_67C8H_validity import coverage as c


class FreeCoverage(unittest.TestCase):
    def test_project_and_depth_margin(self):
        xyz = np.array([[0., 0., -1.], [1., 0., -1.], [2., 0., -1.],
                        [3., 0., -1.], [4., 0., -1.], [0., 0., -.05]])
        image = np.array([[2., 0., .7, 1.005]])
        data = c.project(xyz, np.eye(4), np.eye(3), image)
        np.testing.assert_array_equal(data, [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0],
                                             [1, 0, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 1, 0, 0]])

    def test_last_retirement_and_refresh(self):
        stamp = np.array([1, 0, 1, 0, 0, 1, -1])
        loss = np.zeros(7, dtype=int)
        eligible = np.array([0, 1, 1, 0, 1, 1, 0], dtype=bool)
        c.update(stamp, loss, 25, eligible, np.array([0, 0, 0, 0, 1, 0, 0], dtype=bool),
                 np.array([0, 0, 1, 1, 0, 0, 0], dtype=bool), 24)
        np.testing.assert_array_equal(stamp, [-1, -1, -1, -1, 25, 1, -1])
        np.testing.assert_array_equal(loss, [1, 2, 4, 7, 2, 0, 0])
        c.update(stamp, loss, 26, eligible, np.zeros(7, bool), np.zeros(7, bool), 24)
        np.testing.assert_array_equal(loss, [1, 2, 4, 7, 2, 2, 0])

    def test_partial_observation_matches_g5(self):
        k = np.array([[480., 0., 415.5], [0., 480., 239.5], [0., 0., 1.]])
        cv = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.],
                       [0., -1., 0., 0.], [0., 0., 0., 1.]])
        world = np.stack([cv]*3)
        world[0, 1, 3] = -.4
        d = np.full((3, 480, 832), 3., dtype=np.float32)
        d[2, 250:300, 100:500] = .6
        moves = np.tile([0., 1.], (34, 1))
        moves[1] = 0.
        moves[2:] *= -1
        args = k, world, np.arange(3)/24, d, moves
        results = c.analyze(*args)
        _, base = c.v3.baseline(*args)
        self.assertEqual(set(base), set(results))
        self.assertGreater(results['2']['union_never_seen_new'], 0)
        self.assertEqual(results['2']['missing_start'], results['0']['missing_start'])
        for i, row in results.items():
            self.assertEqual(row['required'], base[i]['required'])
            self.assertEqual(row['missing'], base[i]['missing'])
            self.assertEqual(row['missing'], sum(row[f] for f in c.GAPS))
            self.assertEqual(row['missing'], row['missing_start']+row['missing_extra'])
            self.assertLessEqual(row['union_missing_new'], row['union_missing_extra'])
            self.assertLessEqual(row['union_never_seen_new'], row['union_missing_new'])
            self.assertLessEqual(row['union_missing_extra'], row['union_missing'])
            self.assertLessEqual(row['union_missing'], row['missing'])
        json.dumps(results, allow_nan=False)
