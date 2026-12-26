import unittest

import numpy as np

from experiments.E4_67C8H_validity import timeline as t


class TimelineTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[10., 0., 1.], [0., 10., 1.], [0., 0., 1.]])
        self.pose = np.eye(4)
        self.pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        self.move = [0., 1.]

    def test_observation_states(self):
        old = np.array([[0., 1., 0.], [0., -1., 0.], [0., 1., 0.]])
        for depth, state in [(1., t.SUPPORT), (0., t.INVALID),
                             (.8, t.OCCLUDED), (1.2, t.DEEPER)]:
            frame = np.full((3, 3), depth)
            result, reads, hits = t.project(self.k, self.pose, frame, self.move, old)
            self.assertEqual(result.tolist(), [state, t.OUTSIDE, state])
            self.assertEqual((reads, hits), (1, int(state == t.SUPPORT)))
        result, _, _ = t.project(self.k, self.pose, np.full((3, 3), .8),
                                 [0., .6], np.array([[0., .793, 0.], [.03, .8, 0.]]))
        self.assertEqual(result.tolist(), [t.LOST_SWEEP, t.OFF_RAY])

    def test_point_specific_latest(self):
        states = [[t.SUPPORT, t.SUPPORT, t.OUTSIDE, t.LOST_SWEEP],
                  [t.DEEPER, t.OCCLUDED, t.INVALID, t.SUPPORT],
                  [t.OUTSIDE, t.INVALID, t.OCCLUDED, t.LOST_SWEEP]]
        s = t.summarize_track(np.array(states), np.array([True, False, False]))
        self.assertEqual((s['ever'], s['latest'], s['revoked']), (3, 1, 2))
        self.assertEqual((s['no_information'], s['age'], s['changed_pose']), (1, 2, 1))

    def test_writing_window_cannot_confirm_itself(self):
        for n in (29, 45):
            world = np.repeat(self.pose[None], n, axis=0)
            depth = np.zeros((n, 32, 32))
            depth[[4, n-17], 1, 1] = 1.
            row = t.review(self.k, world, depth, self.move, 0)
            self.assertEqual((row['old'], row['retrospective']['latest']), (1, 1))
            self.assertEqual(row['post']['ever'], 0)
            depth[n-16, 1, 1] = 1.
            row = t.review(self.k, world, depth, self.move, 0)
            self.assertEqual((row['post']['latest'], row['post']['age']), (1, 15))
            self.assertEqual((row['post']['changed_pose'], row['final']), (0, 0))
            self.assertIsNone(t.review(self.k, world, depth, self.move, None))
