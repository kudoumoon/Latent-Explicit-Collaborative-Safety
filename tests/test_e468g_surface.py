import unittest

import numpy as np
import torch

from experiments.E4_68F_relations.closest import geometry as static
from experiments.E4_68G_relations.shared_points import SharedPoints
from experiments.E4_68G_relations.surface import (
    ARMS, Surface, View, closest, inbound, merge_reply, swept, view, warning,
)
from experiments.E4_68G_relations.surface_fit import (
    batch_loss, reply_loss, ticket_mass, validate_change,
)


class TestLocalRelation(unittest.TestCase):
    def test_distance_handles_turning_rest_crossing_and_contact(self):
        x = torch.tensor([[1., 0., 0.], [.2, 0., 0.], [1., 0., 0.]], requires_grad=True)
        end = torch.tensor([[-1., 0., 0.], [.2, 0., 0.], [1., 1., 0.]])
        d = closest(x, end)
        self.assertTrue(torch.allclose(d, torch.tensor([0., .2, 1.])))
        d.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        p = x[None, :1].detach()
        a = torch.tensor([[[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]]])
        u = torch.zeros(1, 1, 2, 3)
        u[0, 0, :, 0] = torch.tensor([.25, .5])
        self.assertTrue(torch.allclose(swept(p, a, u).flatten(), torch.tensor([.5, 1., 1.])))
        u[0, 0, :, 0] = torch.tensor([-.5, 1.])
        self.assertEqual(swept(p, a, u)[0, 0, 0], 0.)

    def test_single_history_matches_F_permutations_and_camera_motion(self):
        data = dict(valid=np.ones((3, 49, 30, 52), bool), z=np.ones((3, 49, 30, 52)),
                    pose=np.tile(np.eye(4), (3, 49, 1, 1)), k=np.tile(np.diag([150., 150., 1.]), (3, 1, 1)),
                    action=np.tile(np.array([[0., 0., 0.], [.7, 0., 0.], [.2, 0., .3]]), (3, 1, 1)))
        data['pose'][:, 0, 2, 3] = .23
        ref = static(data['z'], data['valid'], data['k'], data['action'])
        obs = view(data, 'cpu')
        np.testing.assert_array_equal(obs.g.numpy(), ref.astype(np.float32))
        np.testing.assert_allclose(obs.xyz[:, 0, :, 2].numpy(), 1.23)
        single = {k: x[:1] for k, x in data.items()}
        single['action'] = single['action'][:, [1, 2, 0]]
        one = view(single, 'cpu')
        self.assertTrue(torch.equal(one.g, obs.g[:1, [1, 2, 0]]))
        z = torch.zeros(1, 1560, 2, 3)
        self.assertTrue(torch.equal(warning(one, z)[0], one.g))

    def test_preserve_incoming_mass_and_reverse_only_content(self):
        x = torch.arange(30.).view(1, 5, 3, 2)
        idx = torch.full((1, 5, 3, 4), -1, dtype=torch.int32)
        idx[0, :4, :, 0] = 1
        w = (idx >= 0).float()*.5
        msg = inbound(x, idx, w)
        self.assertTrue(torch.equal(msg[0, 0, 1, :2], x[0, 0].mean(0)-x[0, 4, 1]))
        self.assertTrue(torch.equal(msg[0, 0, :, 2], torch.tensor([0., 1.5, 0.])))
        self.assertTrue(torch.equal(msg[0, 0, :, 3], torch.tensor([1., 0., 1.])))
        x[0, 0, 0, 0] = 123.
        restored = inbound(x, idx, w, 1)
        original = inbound(x, idx, w)
        self.assertTrue(torch.equal(restored[..., 1:], original[..., 1:]))
        self.assertFalse(torch.equal(restored[..., 0], original[..., 0]))

    def test_replacement_changes_only_purchased_sites_and_only_if_observed(self):
        prior = torch.zeros(1, 5, 7)
        prior[..., :6] = .1
        pred = torch.ones(1, 2, 7)
        pred[0, 0, -1] = 0.
        ids = torch.tensor([[1, 3]])
        new = merge_reply(prior, ids, pred, 'measured')
        mirror = merge_reply(prior, ids, pred, 'mirror')
        cov = merge_reply(prior, ids, pred, 'coverage')
        self.assertTrue(torch.equal(new[:, [0, 1, 2, 4]], prior[:, [0, 1, 2, 4]]))
        self.assertTrue(torch.allclose((new+mirror)[..., :6], 2*prior[..., :6]))
        self.assertTrue(torch.equal(cov[..., :6], prior[..., :6]))
        self.assertTrue(torch.equal(cov[..., 6], new[..., 6]))
        pred[..., -1] = 0.
        with self.assertRaisesRegex(ValueError, 'no measured vectors'):
            reply_loss(torch.zeros_like(pred), pred)

    def test_balance_identity_including_no_valid_paid_center(self):
        torch.manual_seed(41)
        b, n = 2, 15
        obs = View(torch.randn(b, 5, n, 3), torch.ones((b, 5, n), dtype=torch.bool),
                   torch.eye(3).repeat(b, 1, 1), torch.randn(b, 6, 3), torch.rand(b, 6))
        obs.valid[1, -1, :2] = False
        ids = torch.tensor([[0, 1], [0, 1]])
        u = torch.randn(b, n, 2, 3)*.08
        moved = u.clone()
        moved[:, :2] -= .05
        b0, d0, _ = warning(obs, u)
        b1, d1, _ = warning(obs, moved)
        for x in (b0, b1):
            self.assertTrue(torch.isfinite(x).all())
        q0, q1 = [ticket_mass(d, obs, ids) for d in (d0, d1)]
        self.assertTrue(torch.equal(b0[1], b1[1]))
        self.assertLess(validate_change(obs, ids, u, moved, b0, b1, q0, q1), 1.e-5)
        moved[:, -2] += .1
        with self.assertRaisesRegex(ValueError, 'unpaid'):
            validate_change(obs, ids, u, moved, b0, b1, q0, q1)

    def test_no_hy_path_in_controls_and_action_equivariance(self):
        torch.manual_seed(905)
        b, n, a = 2, 7, 4
        obs = View(torch.randn(b, 5, n, 3), torch.ones(b, 5, n, dtype=torch.bool),
                   torch.diag(torch.tensor([1., 0., 1.])).repeat(b, 1, 1),
                   torch.randn(b, a, 3), torch.randn(b, a))
        h = torch.randn(b, 5, n, 11)
        edges = (torch.randint(n, (b, 5, n, 4), dtype=torch.int32), .24*torch.rand(b, 5, n, 4))
        order = [3, 0, 2, 1]
        for mode in ARMS:
            m = Surface(mode, channels=11, width=4)
            state, response = m.encode(obs, h, edges)
            if mode in ('links', 'depth'):
                self.assertTrue(torch.equal(response, m.encode(obs, None, edges)[1]))
            else:
                self.assertFalse(torch.equal(response, m.encode(obs, h.neg(), edges)[1]))
            motion = m.knots(obs, state, response)
            self.assertEqual(motion[..., 1].abs().max(), 0.)
            shuffled = obs._replace(actions=obs.actions[:, order], g=obs.g[:, order])
            self.assertTrue(torch.allclose(warning(obs, motion)[0][:, order],
                                           warning(shuffled, motion)[0]))
            for j in range(2):
                sample = obs.subset([j])
                s, e = m.encode(sample, h[[j]], tuple(x[[j]] for x in edges))
                self.assertTrue(torch.allclose(m.knots(sample, s, e), motion[[j]], atol=2e-7))

    def test_full_grid_training_step_all_arms(self):
        torch.manual_seed(161)
        b, n, a = 3, 1560, 34
        obs = View(torch.randn(b, 5, n, 3), torch.ones(b, 5, n, dtype=torch.bool),
                   torch.eye(3).repeat(b, 1, 1), torch.randn(b, a, 3), torch.rand(b, a))
        h = torch.randn(b, 5, n, 5)
        ids = torch.arange(4).repeat(b, 1)
        dense = torch.rand(b, n, 7)
        labels = (torch.rand(b, a), dense, ids, dense[:, :4])
        edges = (torch.randint(n, (b, 5, n, 4), dtype=torch.int32), .24*torch.rand(b, 5, n, 4))
        lo = np.random.default_rng(1).normal(size=(3, a, 5))
        target = SharedPoints(0, np.arange(5), lo, lo+1.e-5, np.arange(2, 34).reshape(16, 2),
                              np.ones(5, bool))
        for arm in ARMS:
            model = Surface(arm, channels=5, width=4)
            loss, parts = batch_loss(model, obs, h, edges, labels, {0: target}, [0])
            self.assertTrue(torch.isfinite(parts).all())
            loss.backward()
            self.assertGreater(model.decode[0].weight.grad.abs().sum(), 0.)
            if arm not in ('depth', 'links'):
                self.assertGreater(model.project.weight.grad.abs().sum(), 0.)

    def test_blind_archive_reconstructs_before_receiving_four_patches(self):
        from experiments.E4_68G_relations.surface_fit import prequery, predict
        torch.manual_seed(573)
        b, n = 3, 31
        obs = View(torch.randn(b, 5, n, 3), torch.ones(b, 5, n, dtype=torch.bool),
                   torch.eye(3).repeat(b, 1, 1), torch.randn(b, 34, 3), torch.randn(b, 34))
        h = torch.randn(b, 5, n, 7)
        edges = (torch.randint(n, (b, 5, n, 4), dtype=torch.int32), .2*torch.rand(b, 5, n, 4))
        model = Surface('surface', channels=7)
        fresh = prequery(model, obs, h, edges)
        frozen = {k: torch.from_numpy(v.copy()) for k, v in fresh.items()}
        ids = torch.arange(4).repeat(b, 1)
        reply = torch.randn(b, 4, 7)
        reply[..., 6] = 1.
        prob, err = predict(model, obs, frozen, ids, reply)
        np.testing.assert_array_equal(fresh['risk'], prob['risk'])
        np.testing.assert_array_equal(prob['motion'][:, 4:], prob['measured_motion'][:, 4:])
        self.assertLess(err, 1.e-5)
        self.assertGreater(np.max(abs(prob['motion'][:, :4]-prob['measured_motion'][:, :4])), 0.)
        frozen['risk'] += .1
        with self.assertRaisesRegex(ValueError, 'unsealed'):
            predict(model, obs, frozen, ids, reply)
