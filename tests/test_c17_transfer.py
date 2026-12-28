import io
import unittest

import numpy as np

from experiments.E4_67C17_intent import transfer as t


def observation(new_value, order='C'):
    high = np.full((2, 480, 832), 3., order=order)
    high[1] = new_value
    stream = io.BytesIO()
    np.savez_compressed(stream, high=high, axes=np.eye(2), loc=np.array([54, 61]),
                        dep=np.ones((13, 60, 80)))
    return stream.getvalue()


def fixture():
    pose = np.eye(4)
    pose[:3] = [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1]]
    a = np.deg2rad(30.)
    axes = np.array([[np.sin(a), np.cos(a)], [-np.sin(a), np.cos(a)]])
    cam = dict(camera_cv=np.tile(pose, (13, 1, 1)), rgb=np.zeros((13, 480, 832, 3), np.uint8))
    old = np.full((480, 832), 3.)
    old[224:256, 576:584] = 1.
    old[224:256, 248:256] = 1.
    cam['rgb'][4, 224:256, 576:584] = 120
    obs = dict(old=old, axes=axes, dep=np.ones((13, 60, 80)), loc=np.array([200, 189]))
    h = np.zeros((2, 30, 52, 2))
    h[0, 14:16, 36] = 1
    h[1, 14:16, 38] = 1
    return cam, obs, h


class TransferTest(unittest.TestCase):
    def test_first_frame_only(self):
        a, b = [t.old_observation(observation(x)) for x in (1., np.nan)]
        self.assertEqual(set(a), {'old', 'dep', 'axes', 'loc'})
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue((a['old'] == 3.).all())
        with self.assertRaisesRegex(ValueError, 'depth layout'):
            t.old_observation(observation(1., 'F'))

    def test_c16_equivalent_features_and_registration(self):
        cam, obs, h = fixture()
        row = t.evidence(cam, obs, h)
        for s in range(2):
            ref = t.f.window(cam, obs, s, h, np.ones_like(h))
            np.testing.assert_array_equal(row['H'][s], ref['affinity'][2])
            np.testing.assert_array_equal(row['RGB'][s], ref['rgb'][0])
            np.testing.assert_array_equal(row['low'][s], ref['coarse'][0])
        with self.assertRaisesRegex(ValueError, 'registration|unregistered'):
            t.evidence(cam, dict(obs, high=obs['old']), h)
        cam['camera_cv'][8, 0, 3] += .1
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            t.evidence(cam, obs, h)

    def test_requests_and_shared_budget(self):
        cam, obs, h = fixture()
        a = {k: v[None] for k, v in t.evidence(cam, obs, h).items()}
        a['base'] = np.array([[['PASS', 'UNKNOWN', 'PASS'], ['REJECT', 'PASS', 'PASS']]])
        a['wide'] = np.array([1])
        params = {}
        for mode in t.MODES:
            for tag, x in zip(('risk', 'tile'), t.intent.design(a, mode), strict=True):
                n = x.shape[-1]
                for j, v in enumerate([np.zeros(n), np.ones(n), np.zeros(n+1)]):
                    params[f'{mode}_{tag}_{j}'] = v
        pred = t.nominate(a, params)
        self.assertNotIn('Z_risk', pred)
        self.assertEqual(pred['batch_wide'].tolist(), [[1, 4]])
        counts = np.zeros_like(a['old'])
        counts[0, 0, 0] = [0, 1, 1]
        counts[0, 1, 4] = [0, 1, 1]
        final, costs = t.decisions(a, pred, counts)
        self.assertEqual(costs['batch_wide'].sum(), 1)
        self.assertEqual(costs['single_H'].sum(), 4)
        self.assertEqual(final['single_H'][0, 0].tolist(), ['PASS', 'UNKNOWN', 'REJECT'])
        self.assertEqual(final['single_H'][0, 1].tolist(), ['REJECT', 'PASS', 'PASS'])
        self.assertEqual(final['batch_wide'][0, 1].tolist(), ['REJECT']*3)
        np.testing.assert_array_equal(final['batch_wide'][0, 0], a['base'][0, 0])
        pred['batch_wide'][0, 1] = -1
        with self.assertRaisesRegex(ValueError, 'shared address'):
            t.decisions(a, pred, counts)

    def test_equal_observations_keep_five_outcomes(self):
        base = np.full((18, 2, 3), 'PASS')
        truth = np.full((18, 5, 2, 3), 'PENETRATION')
        truth[0, 0, 0, 0] = 'CONTACT'
        stats = t.unseen_summary(truth, base)
        self.assertEqual((stats['actions'], stats['action_units'], stats['queries']), (540, 108, 0))
        self.assertEqual((stats['min_binary_errors'], stats['conflicting_units']), (1, 1))
        self.assertEqual(stats['unsafe_pass'], 539)
        self.assertEqual(stats['table']['CONTACT_PASS'], 1)
        with self.assertRaisesRegex(ValueError, 'blind units'):
            t.unseen_summary(truth[:, 0], base)
