import json
import unittest

import numpy as np

from experiments.E4_67C8G_memory import v3


class TestHistoryReview(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[450., 0., 415.], [0., 450., 239.], [0., 0., 1.]])
        self.cv = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.],
                            [0., -1., 0., 0.], [0., 0., 0., 1.]])
        self.move = np.array([0., .8])

    def test_sensor_and_unmodified_snapshot(self):
        dep = np.full((2, 480, 832), 2., np.float32)
        dep[:, 244, 421] = .6
        k, d = v3.reduced(self.k, dep)
        self.assertEqual(d[0, 30, 40], np.float32(.6))
        self.assertEqual(d.dtype, dep.dtype)
        self.assertAlmostEqual(k[0, 2], 39.4)
        poses = np.stack([self.cv, self.cv])
        moves = np.tile(self.move, (34, 1))
        log, queries = v3.baseline(self.k, poses, [0., .1], dep, moves)
        self.assertIsNone(log['unsupported'])
        self.assertEqual(len(queries), 33)
        self.assertEqual(queries['0']['decision'], 'REJECT')
        self.assertEqual(log['headings'], 2)
        json.dumps(queries, allow_nan=False)
        poses[0, 2, 3] = .01
        log, queries = v3.baseline(self.k, poses, [0., .1], dep, moves)
        self.assertEqual(log['unsupported'], 'variable_height')
        self.assertEqual(queries['0']['decision'], 'UNKNOWN')

    def test_current_frame_required(self):
        old = np.array([[0., .5, 0.]])
        dep = np.zeros((480, 832))
        for value, field, tag in ((.5, 'confirmed', 'confirmed'),
                                  (.2, 'occluded', 'no_opportunity'),
                                  (.8, 'deeper', 'observed_mismatch'),
                                  (0., 'invalid', 'no_opportunity')):
            dep[239, 415] = value
            s = v3.confirm(self.k, self.cv, dep, self.move, old)
            self.assertEqual(s[field], 1)
            self.assertEqual(v3.classify(s), tag)
            row = dict(decision='PASS', reviews={'joint': s})
            self.assertEqual(v3.combine(row, 'joint', True),
                             'REJECT' if tag == 'confirmed' else 'PASS')
            self.assertEqual(v3.combine(row, 'V3', True), 'PASS')
        for sample, tag in ((-old, 'no_opportunity'), (old[:0], 'no_old_hit')):
            self.assertEqual(v3.classify(v3.confirm(
                self.k, self.cv, dep, self.move, sample)), tag)

    def test_loc_and_age(self):
        dep = np.broadcast_to(np.full((480, 832), .5), (21, 480, 832))
        world = np.broadcast_to(self.cv, (21, 4, 4))
        r = v3.review(self.k, world, dep, self.move, 7*26+12)
        self.assertEqual(r['tick'], 4)
        self.assertEqual(r['confirmed'], 1024)
        with self.assertRaises(ValueError):
            v3.review(self.k, world, dep, self.move, 390)

    def test_strict_matches_archive(self):
        moves = np.tile(self.move, (34, 1))
        moves[1] = 0.
        p = np.array([[0., .205, 0.], [0., .21, 0.], [.195, .3, 0.],
                      [.194, .3, .3], [0., .4, .5], [0., .8, 0.]])
        native = next(v3.sweep(p, moves))
        np.testing.assert_array_equal(native, np.flatnonzero(v3.strict(p, self.move)))


class StartFrameTest(unittest.TestCase):
    def test_pose_origin_does_not_depend_on_future_translation(self):
        path = np.tile(np.eye(4), (3, 1, 1))
        path[:, 1, 3] = [-1., -.5, 0.]
        local = v3.start_frame(path)
        path[:, :3, 3] += [2., 3., 4.]
        np.testing.assert_array_equal(local, v3.start_frame(path))
        np.testing.assert_array_equal(local[:, 1, 3], [0., .5, 1.])
