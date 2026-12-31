import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import event_read as er


class EventFeatures(unittest.TestCase):
    def inputs(self):
        return dict(z=np.ones((1, 49, 30, 52)), rgb=np.ones((1, 49, 30, 52, 3)),
                    action=np.array([[[1., 0., 0.], [0., 0., 1.], [0., 0., 0.]]]),
                    k=np.array([[[300., 0, 311.5], [0., 300., 179.5], [0., 0., 1.]]]))

    def test_nearest_endpoints_and_absent(self):
        x = self.inputs()
        x['z'][0, :, :, :2] = 0.
        q, g = er.weights(x['z'][0], x['k'][0], x['action'][0])
        self.assertEqual(q.shape, (3, 2, 3, 1560))
        self.assertFalse(q.reshape(3, 2, 3, 30, 52)[..., :2].any())
        self.assertTrue(np.all(np.diff(g[1, :, 0]) > 0))
        np.testing.assert_allclose(q[0, 0, 2], q[2, 0, 2])

    def test_periodic_and_historical_contrast(self):
        x = self.inputs()
        taps = er.ir.wb.TAPS
        h = torch.tensor(taps, dtype=torch.float64)[:, None, None].expand(-1, 1560, 2)
        readings = er.read(0, x, h)
        expected = np.broadcast_to((np.array(er.HISTORY)-48)[None, :, None], (3, 3, 2))
        np.testing.assert_allclose(readings['local'], expected)
        np.testing.assert_allclose(readings['shifted'], expected)
        np.testing.assert_allclose(readings['wrong_time'], np.roll(expected, 1, axis=1))
        np.testing.assert_allclose(readings['rgbd'], 0., atol=1.e-12)
