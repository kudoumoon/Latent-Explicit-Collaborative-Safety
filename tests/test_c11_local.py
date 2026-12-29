import unittest
import numpy as np
import torch

from wms.spatial import Body, SURF, distances
from experiments.E4_67C11_value.foreground_fit import model, predict, SEEDS, COUNT
from experiments.E4_67C11_value.source_check import recheck, support


class LocalCheck(unittest.TestCase):
    def test_recheck(self):
        k = np.array([[1., 0., 2.], [0., 1., 2.], [0., 0., 1.]])
        p = np.array([[0., 0., .75], [0., 0., 1.], [0., 0., -1.], [2., 2., 1.]])
        d = np.full((5, 5), 1.16)
        result = recheck(p, k, np.eye(4), d)
        self.assertEqual(result['deeper'].tolist(), [True, False, False, False])
        d[1, 1] = 0.
        result = recheck(p, k, np.eye(4), d)
        self.assertTrue(result['centre'][0])
        self.assertFalse(result['deeper'].any())
        self.assertFalse(result['valid'].any())

    def test_multiple_support(self):
        paths = np.array([[[0., 0., 1.], [0., 1., 1.]]])
        state = type('State', (), {})()
        v = state.surface = np.zeros(3, SURF)
        v['p'] = [[0., .5, 1.], [.11, .6, 1.], [.3, .5, 1.]]
        v['pixel'] = np.arange(3)
        gap = float(distances(v['p'], paths[0], Body.half)[0]-Body.radius)
        ref = [dict(decision='REJECT', gap=gap, source=dict(tick=0, pixel=0))]
        votes, top = support(state, paths, ref)
        self.assertEqual(votes.tolist(), [[True, True, False]])
        self.assertEqual(top.tolist(), [[True, False, False]])

    def test_writer(self):
        state = torch.get_rng_state()
        try:
            sample = (torch.ones(COUNT, 11, dtype=torch.float64), {})
            y = torch.zeros(1, COUNT, dtype=torch.float64)
            y[:, 5] = 1.
            net, losses = model([sample], y, 'ray', SEEDS[0])
            q = predict(net, sample, 'ray')
            self.assertEqual(len(losses), 5)
            self.assertEqual(len(q), COUNT)
            self.assertTrue(np.allclose(q[0], q, rtol=0, atol=1e-12))
        finally:
            torch.set_rng_state(state)
