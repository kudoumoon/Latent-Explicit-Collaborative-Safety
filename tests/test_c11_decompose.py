"""D1a accounting and sealed-input checks on synthetic data only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_67C11_value.decompose import HEADS, aggregate, inputs, main, split
from experiments.E4_67C11_value.intake import digest, dump


class Decomposition(unittest.TestCase):
    def test_partial_arms(self):
        valid = np.arange(3)[None, :, None] < np.arange(4)
        p = np.array([[[.1, .6, .6, .9], [.5, .5, .1, .2], [.2, .8, .9, .5]]])
        y = np.zeros_like(p)
        y[:, 0] = 1
        expected = [[0, 0, 0, 0, 0], [.16, .16, 0, 0, 0],
                    [.17, .045, .125, .125, 0], [.3, .12, .18, .15, .03]]
        np.testing.assert_allclose(split(p, y, valid)[0], expected, atol=1e-15)
        y[~valid] = 2
        np.testing.assert_allclose(split(p, y, valid)[0], expected, atol=1e-15)

    def test_common_offset_and_stable_drift(self):
        p = np.array([[[.2, .9], [.5, .2], [.8, .5]]])
        y = np.zeros_like(p)
        y[0, 0, 1] = 1
        valid = np.ones_like(p, bool)
        base = split(p, y, valid)
        np.testing.assert_allclose(base[0, 0], [.93, .75, .18, 0, .18])
        drift = split(p+.05, y, valid)-base
        np.testing.assert_allclose(drift[..., 2:], 0., atol=1e-15)
        np.testing.assert_allclose(drift[..., 0], drift[..., 1])
        self.assertTrue((drift[..., 1] > 0).all())

    def test_unequal_scenes(self):
        m = np.array([[1], [2], [3], [1]])
        values = np.array([1., 0., 0., .5])
        parts = np.zeros((4, 1, 5))
        parts[:, 0, :2] = values[:, None]
        row, cell, scene = aggregate(parts, m, np.array([0, 0, 1, 2]))
        self.assertAlmostEqual(row['cell']['brier'], 1.5/7)
        self.assertAlmostEqual(row['scene']['brier'], (1/3+.5)/3)
        np.testing.assert_allclose(cell[:, 0], [.5/4, 1.5/4, 1/6])
        np.testing.assert_allclose(scene[:, 0], [.25, (1/3+.5)/2, 1/6])


class Seals(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d1, self.b2, self.out = [Path(temp.name)/k for k in ('d1', 'b2', 'out')]
        for folder in (self.d1, self.b2, self.out):
            folder.mkdir()
        shape = (30, 3, 34)
        gate = np.ones(shape, bool)
        y = np.zeros(shape, int)
        gate[0, :, 2:6] = False
        y[0, :, 6:8] = 2
        y[0, 0, 8:13] = 2
        table = dict(ix=np.arange(y.size).reshape(shape), y=y, gate=gate)
        self.eval = dict(table, scene=np.arange(30) % 22)
        ref = dict(absolute=dict(brier_n=2947, dynamic_brier=.25),
                   probability=dict(half_pair_mse=0.),
                   stability=dict(scenes=22, scene_brier=.25,
                                  drift=dict(unchanged=dict(n=2942), changed=dict(n=0))))
        delta = dict(absolute=dict(brier_delta=0., scene_delta=0., leave=[0., 0.]))
        summary = dict(absolute={k: ref for k in HEADS},
                       comparisons={'G_H-vs-'+k: delta for k in HEADS if k != 'G_H'})
        self.pin = self.seal(self.d1, 'private.npz', 'predictions', summary,
                             dict(table, **{'a_'+k: np.zeros(shape) for k in HEADS}))

    def seal(self, folder, name, key, summary, arrays):
        (folder/'exit').write_text('0\n')
        np.savez(folder/name, **arrays)
        return dump(folder/'done.json', {key: digest(folder/name),
                                         'summary': dump(folder/'summary.json', summary)})

    def args(self):
        pin = self.seal(self.b2, 'evaluation.npz', 'private', {}, self.eval)
        return self.d1, self.pin, self.b2, pin

    def test_round_trip(self):
        main(self.out, *self.args())
        receipt = json.loads((self.out/'done.json').read_bytes())
        for key, name in [('summary', 'summary.json'), ('private', 'private.npz')]:
            self.assertEqual(receipt[key], digest(self.out/name))
        report = json.loads((self.out/'summary.json').read_bytes())
        self.assertEqual(report['counts']['m'], [36, 0, 5, 979])
        self.assertEqual(report['counts']['moving_m'], [6, 0, 5, 979])
        self.assertEqual(set(report['methods']), set(HEADS))
        self.assertEqual(len(report['comparisons']), len(HEADS)-1)
        with np.load(self.out/'private.npz', allow_pickle=False) as f:
            self.assertEqual(f['parts_G_H'].shape, (30, 34, 5))
            self.assertEqual(f['leave_scene_G_H-vs-G'].shape, (22, 5))

    def test_reordered(self):
        self.eval['ix'] = self.eval['ix'][::-1]
        with self.assertRaisesRegex(ValueError, 'alignment ix'):
            inputs(*self.args())

    def test_tampering(self):
        args = self.args()
        with (self.b2/'evaluation.npz').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            inputs(*args)
        (self.d1/'exit').write_text('1\n')
        with self.assertRaisesRegex(ValueError, 'upstream exit'):
            inputs(*args)
