import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import material_model as m, material_sweep as sweep


class MaterialField(unittest.TestCase):
    def test_matches_independent_clock(self):
        rng = np.random.default_rng(6807)
        for rotation in [np.eye(3), np.linalg.qr(rng.normal(size=(3,3)))[0]]:
            p = rng.normal(size=(81, 3))
            motion = rng.normal(size=(3, len(p), 3))
            motion[:, :9] = 0.
            p[:6, 2] = .25
            action = np.eye(3)
            action[2] = 0.
            plane = np.diag([1., 1., 0.])
            track = np.concatenate((p[None], p[None]-motion[::-1]), 0).transpose(1,0,2)
            ref = sweep.sweep(track, action).T
            for kind, tol in [(torch.float64, 2.e-8), (torch.float32, 2.e-6)]:
                args = (p@rotation, motion@rotation, rotation.T@plane@rotation, action@rotation)
                result = m.clearance(*(torch.tensor(a[None], dtype=kind) for a in args))
                np.testing.assert_allclose(result[0].numpy(), ref, rtol=0, atol=tol)

    def test_pairing_and_mask(self):
        valid = torch.tensor([[1,1,0]], dtype=torch.bool).expand(3, -1)
        active = torch.tensor([[1,0,0]], dtype=torch.bool).repeat(3,1)
        label = torch.randn(3, 3, 3, 3)
        logit = torch.randn(3, 3, requires_grad=True)
        pred = label.clone()
        pred[:, :, 1:] += 20.
        pred.requires_grad_()
        loss = m.terms(logit, pred, valid, active, label)
        self.assertTrue(torch.equal(loss[1:], torch.zeros(2)))
        loss.sum().backward()
        self.assertEqual(logit.grad[:,2].abs().sum(), 0.)
        other = pred.detach().clone()
        other[0, :, 0] += .1
        self.assertGreater(m.terms(logit, other, valid, active, label)[2], 0.)
        active[1, 0] = False
        with self.assertRaisesRegex(ValueError, 'disagree'):
            m.terms(logit, pred, valid, active, label)

    def test_independent_actions(self):
        gap = torch.tensor([[[-.1, .2, -.3], [.2, -.1, -.3]]])
        logits = torch.tensor([[0., 0., 10.]])
        scores = m.concern(logits, gap, torch.tensor([[True, True, False]]))
        self.assertEqual(scores.argmax(-1).tolist(), [[0,1]])
        self.assertTrue((scores <= 0).all())

    def test_local_training_graph(self):
        torch.manual_seed(16)
        h = torch.randn(3,5,9,12)
        obs = torch.randn(3,5,9,16)
        idx = torch.arange(9)[None,None,:,None].expand(3,5,-1,1)
        act = torch.arange(9)[None].expand(3,-1) < 2
        for arm in m.ARMS[:-1]:
            net = m.Material(arm, channels=12)
            source, motion = net(None if arm == 'geometry' else h, (obs,idx,torch.ones_like(idx).float()))
            self.assertEqual(tuple(motion.shape), (3,3,9,3))
            m.terms(source, motion, torch.ones_like(act), act, torch.zeros_like(motion)).sum().backward()
            self.assertTrue(torch.isfinite(net.field[0].weight.grad).all())
            if arm != 'geometry':
                self.assertGreater(net.project[0].weight.grad.abs().sum(), 0.)
