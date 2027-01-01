import unittest

import numpy as np

from wms.paired_arc import chord, paired
from wms.track_certificate import Disk, ERROR


class TestArc(unittest.TestCase):
    def test_chord(self):
        camera = np.zeros(2)
        for r in (.008, .016, .04):
            center = np.array([0., .8])
            anchor = Disk(center, r, 1e-6)
            for angle in (.05, .2, .9):
                a = np.array([-angle, angle])
                points = center+r*np.column_stack((np.sin(a), -np.cos(a)))
                points[1, 1] += ERROR
                for p in (points, points[::-1]):
                    disk = chord(p, anchor, camera)
                    self.assertLess(np.linalg.norm(disk.center-center), disk.error)

    def test_sign_and_self_confirmation(self):
        camera = np.zeros(2)
        a = Disk(np.array([0., .8]), .016, ERROR)
        self.assertIsNone(chord(np.array([[0., .7], [0., .71]]), a, camera))
        self.assertIsNone(chord(np.array([[0., .7], [0., .7]]), a, camera))
        w = np.array([-.5, .5, 0])
        points = a.center+.016*np.column_stack((np.sin(w), -np.cos(w)))
        self.assertEqual(paired(points[:2], points[:2], camera, .5), ([], []))
        self.assertEqual(len(paired(points[:2], points, camera, .5)[0]), 1)
        self.assertEqual(len(paired(points[:2], points+[.3, 0.], camera, .5)[0]), 0)
