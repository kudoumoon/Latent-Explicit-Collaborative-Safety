"""Synthetic checks only. No SafeMoveBench records or development labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C17_intent import natural as b


class NaturalPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1702)
        theta = np.linspace(-1., 1., 34)
        d = np.repeat([0., .25, .5, .75, 1.], [1, 9, 9, 9, 6])
        motion = np.column_stack((d*np.sin(theta), np.zeros_like(d), d*np.cos(theta)))
        cls.actions = np.tile(motion, (9, 1, 1))
        cls.rays = rng.normal(size=(9, 12, 6))
        cls.visual = rng.normal(size=(9, 12, 40))
        cls.y = rng.integers(0, 2, (9, 34))
        cls.y[:, 0] = -1
        cls.y[0, 3:5] = -1
        cls.group = np.arange(9).reshape(-1, 3)
        cls.proof = rng.random((9, 12, 34, 1)) > .87
        cls.args = cls.actions, cls.rays, cls.visual
        cls.w, _ = b.fit(*cls.args, cls.y, cls.group, cls.proof)
        cls.pred = b.predict(*cls.args, cls.w)

    def test_angles_and_stop(self):
        x = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]]])
        r = np.zeros((1, 2, 6))
        r[0, 0, 3], r[0, 1, 5] = 2., 3.
        move, phi = b.basis(x, r)
        np.testing.assert_array_equal(move[0, 0], 0.)
        np.testing.assert_array_equal(phi[0, :, 0, 1:], 0.)
        np.testing.assert_array_equal(phi[0, :, 1:, 2], np.eye(2))
        np.testing.assert_array_equal(phi[0, :, 1:, 3], [[0., -1.], [1., 0.]])
        with self.assertRaisesRegex(ValueError, 'vertical ray'):
            b.basis(x, r*0.)
        self.assertFalse(set(b.RAY_COLS) & {5, 6})

    def test_training_only_and_big_endian(self):
        ids = np.arange(144)[None]
        ids[0, -1] = 18719
        proof = np.zeros((1, 34, 18720), bool)
        proof[0, 1, [0, 7, 8, 18719]] = True
        proof[0, 0, 1] = True
        packed = np.packbits(proof, axis=-1)
        y = np.zeros((1, 34))
        y[:, 0] = -1
        with patch.object(b, 'N', 1), patch.object(b, 'check', return_value=dict(
                prep=b.PINS['prep1'], train=dict(data='hash'))), patch.object(
                    b, 'select', return_value=(np.ones((1, 18720), bool), packed)) as read:
            truth, counts = b.training_events(Path('only'), ids, y)
            read.assert_called_once_with(Path('only/train.npz'), 'hash', ('valid', 'proof'))
        self.assertEqual(counts['positive'], 4)
        np.testing.assert_array_equal(truth[..., 0], proof[:, :, ids[0]].transpose(0, 2, 1))

    def test_reversal_single_query_other_histories_and_order(self):
        a, r, f = (v.copy() for v in self.args)
        reverse = b.predict(a[:, ::-1], r, f, self.w)
        perm = np.arange(12)[::-1]
        reordered = b.predict(a, r[:, perm], f[:, perm], self.w)
        a[1:] *= 2
        r[1:] += 2
        f[1:] += 10
        one = b.predict(a[:1, 2:3], r[:1], f[:1], self.w)
        altered = b.predict(a, r, f, self.w)
        for key, value in self.pred.items():
            np.testing.assert_array_equal(reverse[key][:, ::-1], value)
            np.testing.assert_allclose(one[key], value[:1, 2:3], atol=1.e-12)
            np.testing.assert_array_equal(altered[key][0], value[0])
            expected = value[..., perm] if value.ndim == 3 else value
            np.testing.assert_allclose(reordered[key], expected, atol=1.e-12)

    def test_two_supervisions_and_exclusions(self):
        p = self.proof.copy()
        for h, a in np.argwhere(self.y < 0):
            p[h, :, a] = ~p[h, :, a]
        same, _ = b.fit(*self.args, self.y, self.group, p)
        np.testing.assert_array_equal(same['source'], self.w['source'])
        other, _ = b.fit(*self.args, self.y, self.group, ~p)
        np.testing.assert_array_equal(other['risk'], self.w['risk'])
        self.assertFalse(np.allclose(other['source'], self.w['source']))
        inverted = np.where(self.y < 0, -1, 1-self.y)
        other, _ = b.fit(*self.args, inverted, self.group, p)
        np.testing.assert_array_equal(other['source'], self.w['source'])
        self.assertFalse(np.allclose(other['risk'], self.w['risk']))

    def test_exported_logits_reconstruct_training_design(self):
        w = self.w
        move, phi = b.basis(self.actions, self.rays)
        scale = w['ray_scale']
        r = (self.rays-scale[:-1])/scale[-1]
        visual = b.embed(self.visual, w)
        d = np.concatenate((move, b.cross(phi, r), b.cross(phi, visual)), -1)
        mu, mul = w['scales']
        expected = (d-mu)*mul @ w['weight'][1:] + w['weight'][0]
        np.testing.assert_allclose(self.pred['logit'], expected, atol=1.e-12)
        cut = b.predict(self.actions, self.rays, None, w, cut=True)
        np.testing.assert_array_equal(cut['logit'], self.pred['offset'])
        np.testing.assert_allclose(expected-cut['logit'], self.pred['part'].sum(-1), atol=1.e-12)
        with self.assertRaisesRegex(ValueError, 'visual alignment'):
            b.predict(self.actions, self.rays, None, w)

    def test_serialized_model_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            digest = b.save(root, 'H', self.w)
            (root/'exit').write_text('0')
            pin = b.dump(root/'done.json', dict(stage='blind', parents=b.PARENTS,
                         script=b.digest(b.__file__), weights={'H': digest}))
            p = b.predict(*self.args, b.model(root, pin))
            for key, value in self.pred.items():
                np.testing.assert_array_equal(p[key], value)
            (root/'H.npz').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'weight digest'):
                b.model(root, pin)

    def test_synthetic_blind_reload(self):
        n = len(self.y)
        ids = np.tile(np.arange(144), (n+90, 1))
        actions = np.repeat(self.actions[:1], n+90, axis=0)
        rng = np.random.default_rng(1703)
        rays = rng.normal(size=(*ids.shape, 6))
        proof = np.tile(self.proof, (1, 12, 1, 1))
        stub = ids, actions, rays, {}, self.y, self.group, proof, {}
        vis = rng.normal(size=(*ids.shape, 32))
        with TemporaryDirectory() as temp, patch.object(b, 'N', n), \
                patch.object(b, 'inputs', return_value=stub), \
                patch.object(b.role, 'column', return_value=vis), patch('builtins.print'):
            root = Path(temp)
            b.blind(root, None, None, None, None)
            (root/'exit').write_text('0')
            pin = b.digest(root/'done.json')
            result = b.sealed(root, pin)
            self.assertEqual(result['source__H'].shape, (90, 34, 144))
            self.assertTrue(np.array_equal(result['offset__H'], result['logit__cut']))
            w = b.model(root, pin)
            pred = b.predict(actions[n:n+1, :1], rays[n:n+1], vis[n:n+1], w)
            for name, value in pred.items():
                np.testing.assert_allclose(result[name+'__H'][:1, :1], value, atol=1.e-12)
            (root/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'blind provenance'):
                b.sealed(root, pin)

    def test_missed_and_unknown_are_distinct(self):
        shape = (90, 34)
        idx = np.arange(3060).reshape(shape)
        proof = np.zeros((*shape, 144), bool)
        proof[..., 0] = idx < 91
        z = dict(label=np.where(idx < 228, 'BLOCK', 'FREE'), v3=np.where(idx < 86, 'UNKNOWN', 'REJECT'),
                 scope__miss_all44_absent=idx < 73, scope__grid=idx < 130, proof=proof,
                 unit=np.broadcast_to(np.arange(90)[:, None], shape),
                 query__dual_geo=idx < 11, query__near=idx < 16)
        scope = b.panels(z, np.where(idx % 2 == 0, -1., 0.))
        self.assertEqual(scope['H_miss'].sum(), 114)
        self.assertEqual(scope['unknown_H_miss'].sum(), 43)
        x = {'source__'+k: proof.astype(float) for k in b.READS}
        x.update({'part__'+k: -proof.astype(float) for k in (*b.VISUAL, 'roll')})
        ref = dict(proof__proof_geo=(idx < 91).astype(int), proof__proof_H=(idx < 91).astype(int))
        report, raw = b.location(x, z, ref, scope, np.arange(30) % 22)
        four = report['4']
        self.assertEqual(four['proposal_H']['H_miss']['hits'], 46)
        self.assertEqual(four['proposal_H']['unknown_H_miss']['hits'], 43)
        self.assertEqual(four['part_H']['BLOCK']['hits'], 0)
        self.assertEqual(four['dual_geo']['BLOCK']['hits'], 11)
        self.assertEqual(raw['first__part_H'][0, 0], 144)
        json.dumps(report, allow_nan=False)
