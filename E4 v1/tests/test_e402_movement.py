"""D03 post-processing checks with synthetic event streams only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_02_movement import effects as e


def write_fixture(path, ref=None):
    path.mkdir()
    (path / 'exit_code').write_text('0')
    start = dict(stage='start', seeds=e.SEEDS, layers=e.LAYERS, gpu='test', torch='test')
    h = e.digest(b'test')
    rows = [start]
    if ref:
        start.update(pairs=e.PAIRS, d01_events=e.digest((ref / 'events.jsonl').read_bytes()))
    else:
        rows.append(dict(module='vae', dtype='torch.float32'))
        rows.extend(dict(stage='encode', seed=i, world=w, z=h, seconds=1)
                    for i in e.SEEDS for w in 'OLR')
    rows.append(dict(module='transformer/480p_i2v', dtype='torch.bfloat16'))
    for i in e.SEEDS:
        order = e.PAIRS if ref else ('LL', 'RR')
        if not i % 2:
            order = order[::-1]
        for w in 'OLR':
            ctx = dict(seed=i, world=w, kv=h, seconds=1)
            rows.append(dict(stage='write', **ctx, hidden=[h]*6, noise=h, z=h, visual_bytes=5520752640))
            for pair in order:
                info = dict(pair=pair) if ref else dict(side=e.NATURAL[pair])
                value = 0. if w == 'O' else (.75 if pair[0] == w else .25)
                delta = {}
                for layer in e.TARGETS:
                    norm = 4. if layer == '27' else 2.
                    d = value if layer == '27' else value / 2
                    delta[layer] = dict(delta=d, na=norm, nb=norm, diff=d*norm)
                hashes = {k: e.digest((w+pair+k).encode()) for k in e.TARGETS}
                rows.append(dict(stage='query', **ctx, **info, hashes=hashes, delta=delta))
            if not ref:
                if i == e.SEEDS[0]:
                    rows.extend(dict(stage='reverse', **ctx, side=e.NATURAL[p], same=True)
                                for p in order[::-1])
                rows.append(dict(stage='saved', seed=i, world=w, kv_unchanged=True))
    rows.append(dict(stage='end', allocated=1, reserved=2))
    (path / 'events.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    return rows


@patch.object(e, 'SEEDS', (11, 12, 13))
class MovementTest(unittest.TestCase):
    def test_reversed_side_and_simple_effects(self):
        x = np.array([[[9., 4., 2., 1.], [1., 5., 8., 10.]]])
        a = e.contrasts(x)
        np.testing.assert_array_equal(a['S'], [[8, 9]])
        np.testing.assert_array_equal(a['T'], [[2, 3]])
        np.testing.assert_array_equal(a['P'], [[5, 6]])
        np.testing.assert_array_equal(a['C'], [[3, 3]])
        np.testing.assert_array_equal(a['pose_at_code_L'], [[7, 7]])
        np.testing.assert_array_equal(a['pose_at_code_R'], [[3, 5]])
        np.testing.assert_array_equal(a['code_at_pose_L'], [[5, 4]])
        np.testing.assert_array_equal(a['code_at_pose_R'], [[1, 2]])

    def test_gate(self):
        d = {k: dict(S=dict(mean=-1.), T=dict(mean=1.)) for k in 'LR'}
        d['both'] = dict(S=dict(ci95=[-2., -.1]), T=dict(ci95=[.1, 2.]))
        self.assertEqual(e.decision(d), 'code')
        for wrong in (-.1, 0.):
            d['R']['T']['mean'] = wrong
            self.assertEqual(e.decision(d), 'undetermined')
        d['R']['T']['mean'] = 1.
        d['both']['T']['ci95'] = [0., 2.]
        self.assertEqual(e.decision(d), 'undetermined')

    def test_full_stream_and_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            ref, gpu, out = (Path(folder)/name for name in ('d01', 'd03', 'results'))
            write_fixture(ref)
            write_fixture(gpu, ref)
            e.analyze(gpu, ref, out)
            s = json.loads((out/'summary.json').read_text())
            self.assertEqual(s['audit']['natural_tensor_matches'], 3*6*7)
            self.assertEqual(s['effects']['primary']['both']['S']['ci95'], [.375, .375])
            self.assertEqual(s['larger_absolute_contrast'], 'pose')
            self.assertEqual(s['raw']['27']['both']['P']['mean'], 2.)
            self.assertEqual(s['raw']['33']['both']['P']['mean'], .5)
            self.assertNotIn('primary', s['raw'])
            self.assertEqual(len((out/'cells.csv').read_text().splitlines()), 1+3*7*4)
            self.assertEqual(len((out/'effects.csv').read_text().splitlines()), 1+3*15*3)
            with self.assertRaises(FileExistsError):
                e.analyze(gpu, ref, out)

    def test_failed_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            ref, gpu = Path(folder)/'d01', Path(folder)/'d03'
            write_fixture(ref)
            rows = write_fixture(gpu, ref)
            for item, key, value, error in [
                (rows[0], 'd01_events', e.digest(b'new'), 'source hash'),
                (rows[2], 'visual_bytes', 1, 'visual cache'),
                (rows[2], 'hidden', [e.digest(b'changed')]*6, 'D01 write'),
                (rows[3]['hashes'], 'output', e.digest(b'unpaired'), 'natural hashes'),
                (rows[4], 'pair', 'RL', 'event order'),
                (rows[4], 'kv', e.digest(b'changed'), 'mismatch'),
                (rows[4]['delta']['0'], 'delta', .5, 'symmetric delta'),
            ]:
                old = item[key]
                item[key] = value
                (gpu/'events.jsonl').write_text('\n'.join(map(json.dumps, rows)))
                with self.assertRaisesRegex(ValueError, error):
                    e.audit(gpu, ref)
                item[key] = old
