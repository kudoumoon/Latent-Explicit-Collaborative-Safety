import unittest

import numpy as np
from experiments.E4_67C9_motion.support import variation, confidence
from experiments.E4_67C9_motion.metrics import ANGLE, LENGTH


class TrackSupport(unittest.TestCase):
    def test_length_confound(self):
        theta = np.deg2rad(ANGLE)
        a = np.stack((np.sin(theta), np.zeros(34), np.cos(theta)), axis=1)*LENGTH[:, None]/4
        d = np.stack((LENGTH, np.ones(34)))
        self.assertEqual(confidence(d)['rank'], 2)
        self.assertEqual(variation(d, a)['equal_rank'], 0)
        self.assertLess(variation(d, a)['orthogonal'], 1.e-21)
        d[0, 3] += .5
        self.assertEqual(variation(d, a)['equal_rank'], 1)
        self.assertGreater(variation(d, a)['orthogonal'], .1)
        self.assertEqual(variation(d[:0], a)['total'], 0.)
