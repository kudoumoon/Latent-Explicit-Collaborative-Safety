import unittest
import numpy as np
from experiments.E4_67C11_value.continuation import later, ANCHORS
from experiments.E4_67C11_value.continuation_score import describe, rates


class Continuation(unittest.TestCase):
    def test_no_denominator(self):
        self.assertIsNone(describe(rates(np.zeros(2, bool), np.zeros(2, bool), np.arange(2)))['mean'])
        d = describe(np.array([.5, np.nan, 1.]))
        self.assertEqual(d['mean'], .75)
        self.assertEqual(d['leave'], [.5, 1.])

    def test_strict_forward_at_unused_depth_clock(self):
        shape = (2, 8, 2)
        d = dict(tick=np.tile(ANCHORS, (2, 1)), velocity=np.zeros((*shape, 3)),
                 xyz=np.zeros((2, 8, 3)), locked=np.ones(shape, bool), visible=np.ones((2, 8), bool),
                 available=np.ones((*shape, 3), bool), accepted=np.zeros((*shape, 3), bool),
                 static_row=np.ones((2, 8)), row=np.ones((*shape, 3)), endpoint_row=np.ones(shape),
                 both=np.zeros((2, 34, 8, 2), bool))
        d['velocity'][..., 0] = .8
        d['xyz'][..., 2] = 1.
        depth = np.full((49, 360, 624), 2., dtype=np.float32)
        depth[21:46:4, 186, 358] = 1.
        obs = dict(K_rgb=np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]]),
                   camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24, depth_m=depth)
        r = later(d, obs)
        self.assertEqual(r['added'].sum(), 42)
        self.assertEqual(r['logical'].sum(), 252)
        self.assertEqual(r['only_positive'].sum(), 14)
        self.assertEqual(r['mid'].sum(), 0)
