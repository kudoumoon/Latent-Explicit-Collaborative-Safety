"""Synthetic, CPU-only tests for C17-E."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C17_intent import focus as e


def sample(n=15, m=12):
    rng = np.random.default_rng(1705)
    d = np.repeat([0., .25, .5, .75, 1.], [1, 9, 9, 9, 6])
    theta = np.linspace(-1, 1, len(d))
    a = np.stack((d*np.sin(theta), np.zeros_like(d), d*np.cos(theta)), -1)
    x = np.tile(a, (n, 1, 1))
    phi = rng.random((n, 34, m, 12))
    context = rng.normal(size=(n, m, 13))
    vis = rng.normal(size=(n, m, 23))
    aux = rng.normal(size=(n, m, 12))
    aux[..., 2:4] = rng.integers(0, 2, size=(n, m, 2))
    y = rng.integers(0, 2, (n, 34))
    y[:, 0] = -1
    y[0, 1:3] = -1
    proof = rng.random(size=(n, m, 34, 1)) > .8
    folds = np.arange(n)//3 % 5
    return x, phi, context, vis, aux, y, proof, folds


class MotionTrust(unittest.TestCase):
    def test_sync_segments_and_missing_hypotheses(self):
        a = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
        row = dict(xyz=np.array([[1., 0., 0.]]), time=np.array([-.5]), score=np.ones(1),
                   support=np.zeros((1, 10)), cv=np.zeros((1, 5, 2)), quad=np.zeros((1, 5, 2)))
        row['support'][0, 0] = 1
        row['cv'][0, :, 0] = np.arange(5)/4.
        phi, x, _ = e.geometry(row, a)
        np.testing.assert_allclose(phi[1, 0, :4], 1./(1.+(np.arange(3, -1, -1)/.8)**2))
        np.testing.assert_allclose(phi[1, 0, 4:8], 1./26.)
        np.testing.assert_array_equal(phi[..., 8:], 0.)
        row['quad'] += 3.
        rev, y, _ = e.geometry(row, a[::-1])
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(rev[::-1], phi)
        np.testing.assert_array_equal(e.geometry(row, a[1:2])[0], phi[1:2])

    def test_teacher_mask_and_independence(self):
        _, phi, _, _, _, y, p, _ = sample()
        source = e.teachers(phi, p, y)[0]
        for i, j in np.argwhere(y < 0):
            p[i, :, j] = ~p[i, :, j]
        np.testing.assert_array_equal(source, e.teachers(phi, p, y)[0])
        p[2] = ~p[2]
        new = e.teachers(phi, p, y)[0]
        np.testing.assert_array_equal(source[:2], new[:2])
        self.assertFalse(np.array_equal(source[2], new[2]))

    def test_fold_exclusion_feature_statistics_and_labels(self):
        _, phi, x, v, _, y, p, fold = sample()
        target = e.teachers(phi, p, y)[0]
        v0, w0, _ = e.fit_sources(x, v, target, fold)
        changed = target.copy()
        changed[fold == 2] += 7.
        v1, w1, _ = e.fit_sources(x, v, changed, fold)
        np.testing.assert_array_equal(v0[fold == 2], v1[fold == 2])
        self.assertFalse(np.allclose(v0[fold == 0], v1[fold == 0]))
        x[fold == 2] += 20.
        v[fold == 2] *= 3.
        _, w2, _ = e.fit_sources(x, v, changed, fold)
        for name, value in w0.items():
            if name.startswith('fold2__'):
                np.testing.assert_array_equal(value, w2[name])
        self.assertFalse(np.array_equal(w0['fold-1__coef'], w1['fold-1__coef']))

    def test_direct_ridge_agrees_with_disjoint_statistics(self):
        _, phi, x, v, _, y, p, fold = sample()
        target = e.teachers(phi, p, y)[0]
        _, w, _ = e.fit_sources(x, v, target, fold)
        live = fold != 1
        context, visual = x[live].reshape(-1, x.shape[-1]), v[live].reshape(-1, v.shape[-1])
        for z in (context, visual):
            e.role.normalize(z, len(z))
        raw = np.column_stack([context, visual])
        _, expected = e.role.ridge(raw, target[live].reshape(len(raw), -1))
        np.testing.assert_allclose(expected['coef'], w['fold1__coef'], atol=1.e-12)

    def test_shared_source_affects_geometry_readout(self):
        _, phi, x, v, info, y, p, folds = sample()
        teacher = e.teachers(phi, p, y)[0]
        oof, _, _ = e.fit_sources(x, v, teacher, folds)
        z = e.nominate(phi, oof)
        normal = e.focused(phi, info, z)
        altered = e.focused(phi, info, np.roll(z, 1, axis=-1))
        np.testing.assert_array_equal(normal[0], altered[0])
        self.assertFalse(np.array_equal(normal[1], altered[1]))
        self.assertFalse(np.array_equal(normal[2], altered[2]))
        reverse = e.focused(phi[:, ::-1], info, z[:, ::-1])
        for a, b in zip(normal, reverse):
            np.testing.assert_array_equal(a[:, ::-1], b)

    def test_queue_no_alarm_gate_and_navigation_not_filtered(self):
        action = np.ones((2, 8, 3))
        action[:, 0] = 0.
        label = np.array([['STOP', 'BLOCK', 'FREE', 'FREE', 'FREE', 'CONTACT', 'BLOCK', 'navigation']]*2)
        v3 = np.full(label.shape, 'UNKNOWN')
        v3[0, 1] = 'REJECT'
        z = dict(label=label, actions=action, v3=v3, scene=np.array([0, 1]))
        risk = np.tile(np.arange(8)-9., (2, 1))
        scores = dict(H=risk, base=risk[:, ::-1])
        hits = dict(H=label == 'BLOCK', wrong=label == 'FREE')
        report, raw = e.budget(scores, hits, z)
        self.assertEqual(report['H']['selected'], 8)
        self.assertEqual(report['H']['selected_by_label']['navigation'], 2)
        self.assertEqual(report['H']['sources']['H']['without_alarm'], 2)
        self.assertEqual(report['H']['sources']['H']['requests'], 32)
        self.assertEqual(report['base']['sources']['H']['hit'], 1)
        self.assertFalse(raw['queue__base'][0, 1])
        self.assertFalse(raw['queue__base'][:, 0].any())
        json.dumps(report, allow_nan=False)

    def test_synthetic_blind_archive_and_single_query(self):
        n = 15
        a, phi, x, v, info, y, p, fold = sample(n+90, 144)
        ids = np.tile(np.arange(144), (len(a), 1))
        bundle = ids, a, x[..., -6:], {}, y[:n], np.arange(n).reshape(-1, 3), p[:n], {}
        with TemporaryDirectory() as temp, patch.object(e.b, 'inputs', return_value=bundle), \
                patch.object(e, 'panel', return_value=(phi, x, info)), \
                patch.object(e, 'check', return_value={'audit': 's'}), \
                patch.object(e.b, 'select', return_value=[fold[:n]]), \
                patch.object(e.role, 'column', return_value=v), patch('builtins.print'):
            root = Path(temp)
            e.blind(root, None, None, root, None)
            meta = json.loads((root/'done.json').read_text())
            e.check.return_value = meta
            raw = e.sealed(root, 'pin')
            use = slice(n, n+1)
            for name in e.MODES:
                w = e.model(root, 'pin', name)
                visual = None if name == 'geo' else v[use]
                source, score = e.predict(a[use, :1], phi[use, :1], x[use], info[use], visual, w)
                np.testing.assert_allclose(source, raw['source__'+name][:1, :1], atol=1.e-12)
                np.testing.assert_allclose(score, raw['logit__'+name][:1, :1], atol=1.e-12)
            (root/'training.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                e.sealed(root, 'pin')
