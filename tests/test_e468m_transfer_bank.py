import io
import unittest

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_68M_relations import fixed_replay, persistent_field
from experiments.E4_68M_relations import transfer_bank as transfer, transport_basis


def public_rows(n):
    z = np.ones((n, 49, 30, 52), np.float32)
    z += np.arange(n)[:, None, None, None] * .1
    z[:, 24:48, 3:10, 4:20] += .04
    z[:, 42, 7, 5] = 0
    z[:, 48, 11, 23] = 0
    pose = np.tile(np.eye(4), (n, 49, 1, 1))
    pose[:, :24, 0, 3] = .2
    k = np.tile([[300., 0., 312.], [0., 300., 180.], [0., 0., 1.]], (n, 1, 1))
    theta = np.arange(34) * (2*np.pi/33)
    action = np.stack((np.cos(theta), np.zeros_like(theta), np.sin(theta)), -1)
    action[-1] = 0
    return dict(z=z, valid=z > 0, pose=pose, k=k, action=np.tile(action, (n, 1, 1)))


class TransferBank(unittest.TestCase):
    @torch.no_grad()
    def test_m8b_geometry_only_reordered_subset(self):
        public = public_rows(3)
        bank = transport_basis.build(public, 'cpu')
        rows = np.array([2, 0])
        piece = transport_basis.build({k: v[rows] for k, v in public.items()}, 'cpu')
        for x, y in zip(bank.batch(rows), piece, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6818)
            net = transport_basis.Transport('geometry').eval()
        source = net(None, bank.batch(rows))[0]
        self.assertEqual(source.shape, (2, 1560))
        torch.testing.assert_close(source, net(None, piece)[0], atol=0, rtol=0)

    def test_stable_order_precision_and_scope(self):
        public = public_rows(2)
        expected = fixed_replay.designs(persistent_field.features(public))['stable']
        x = transfer.stable(public, torch.device('cpu'))
        self.assertEqual(x.shape, (2, 34, 30))
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_array_equal(x, expected)
        public['pose'][1, 25, 0, 3] = .001
        for fn in (transport_basis.build, transfer.stable):
            with self.assertRaisesRegex(ValueError, 'stationary'):
                fn(public, 'cpu')

    def test_frozen_archive_only_and_constant_columns(self):
        features = transfer.stable(public_rows(2))
        rng = np.random.default_rng(18)
        weight, mean = rng.normal(size=31), rng.normal(size=30)
        scale = rng.uniform(.3, 2., 30)
        keep = np.arange(30) % 3 != 0
        scale[~keep] = 0.
        buf = io.BytesIO()
        np.savez(buf, stable_2_weight=weight, stable_2_mean=mean,
                 stable_2_scale=scale, stable_2_keep=keep)
        buf.seek(0)
        expected = expit(((features[..., keep]-mean[keep])/scale[keep])
                         @ weight[1:][keep] + weight[0])
        with np.load(buf) as params:
            score = transfer.score_fixed(features, params, 2)
            self.assertEqual(score.dtype, np.float64)
            np.testing.assert_allclose(score, expected, atol=1.e-14, rtol=0.)
            features[..., ~keep] = 50.
            again = transfer.score_fixed(features[1:], params, 2)
            np.testing.assert_array_equal(again, score[1:])
            with self.assertRaises(KeyError):
                transfer.score_fixed(features, params, 1)
            invalid = dict(params)
            invalid['stable_2_scale'][1] = 0.
            with self.assertRaisesRegex(ValueError, 'coefficients'):
                transfer.score_fixed(features, invalid, 2)
