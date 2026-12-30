import unittest
import numpy as np
import torch

from experiments.E4_68M_relations import curve_exchange as c


class Exchange(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6815)
        n = 7
        self.h = torch.randn(2, 5, n, 9)
        ids = torch.arange(n)[None, None, :, None].expand(2, 5, -1, 3)
        self.x = (torch.randn(2, 5, n, 16), ids, torch.full(ids.shape, .3),
                  torch.randn(2, n, 3), torch.randn(2, 4, 3), torch.ones(2, n, dtype=torch.bool))
        self.fixed = torch.randn(2, 4)
        self.law = dict(weight=torch.ones(2, 1), bias=torch.zeros(2))
        self.masks = dict(matched=np.array([0, 2]), clear=np.array([1, 5]))

    @torch.no_grad()
    def test_gates(self):
        for arm in c.ARMS:
            net = c.Curve(arm, channels=9)
            fields = c.alternate(net, self.h, self.x)
            z, u = c.paired(self.x, fields, self.masks, 1, self.fixed, self.law)
            self.assertEqual(z.shape, (3, 4, 2, 4, 5))
            np.testing.assert_allclose(z[..., 3]+z[..., 4], z[..., 0]-z[:, :1, ..., 0],
                                       rtol=1.e-6, atol=1.e-7)
            self.assertEqual(u.shape, (3, 2, 2, 6))
            self.assertTrue((z[..., 1] >= self.fixed.sigmoid().numpy()-1.e-6).all())
            np.testing.assert_array_equal(z[2, 3, :, :, 0], -net(self.h.flip(0), self.x)['gap'])
            if arm == 'geometry':
                np.testing.assert_array_equal(z, np.broadcast_to(z[:, :1], z.shape))
            if arm == 'single':
                np.testing.assert_array_equal(z[1], z[2])
                np.testing.assert_array_equal(z[0], np.broadcast_to(z[0, :1], z[0].shape))
            with self.assertRaisesRegex(ValueError, 'control masks'):
                c.paired(self.x, fields, {k: [1] for k in self.masks}, 1, self.fixed, self.law)

    def test_unchanged_outside(self):
        a, b = self.h[0], self.h[1]
        for ids in (torch.tensor([3, 4]), torch.tensor([], dtype=torch.long)):
            other = torch.tensor([i for i in range(a.size(1)) if i not in ids])
            changed = c.splice(a, b, ids)
            self.assertTrue(torch.equal(changed[:, other], a[:, other]))
            self.assertTrue(torch.equal(changed[:, ids], b[:, ids]))
            self.assertTrue(torch.equal(c.splice(a, a, ids), a))

    def test_selective(self):
        z = np.zeros((3, 2, 3, 4, 2, 4, 5), np.float32)
        z[:, :, :, 0, 0, 0] = .75
        z[:, :, :, 1, 0, 0] = .25
        z[:, :, :, 2, 0, 0] = .5
        z[:, :, :, 2, 0, 2] = .125
        panel = [(3, 0, 1, 0, [2], {}), (4, 0, 1, 0, [], {})]
        metrics = c.measures(z, panel, np.array([[2, 0, 1, 1], [0, 0, 1, 3]]))
        for slot in c.SLOTS:
            self.assertTrue((metrics[slot+'_risk_net'] == .25).all())
            self.assertTrue((metrics[slot+'_alarm_net'] == 1).all())
            self.assertTrue((metrics[slot+'_gap_alarm_net'] == 0).all())
            self.assertTrue((metrics[slot+'_risk_unchanged_selective'][:, 0] == .125).all())
            self.assertTrue(np.isnan(metrics[slot+'_risk_unchanged_selective'][:, 1]).all())
        result = c.contrast(dict(curve=metrics, broadcast=metrics), panel)
        self.assertEqual(result['broadcast']['curve_minus_joint_risk_net']['mean'][-1], 0.)
