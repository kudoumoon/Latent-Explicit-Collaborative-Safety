"""Synthetic fixtures for D01 analysis. No model, renderer or experiment layouts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_02_history import analyze as a


def query(value):
    return dict(delta={k: dict(na=1., nb=1., diff=value, delta=value) for k in a.TARGETS},
                hashes={k: a.digest(str(value).encode()) for k in a.TARGETS})


def fixture(path):
    events = [dict(stage='start', seeds=list(a.SEEDS), layers=list(a.LAYERS),
                   gpu='fixture', torch='fixture'), dict(module='vae', dtype='torch.float32')]
    h = a.digest(b'fixture')
    fixed = np.ones(1)
    image_hash = a.digest(fixed.tobytes())
    z = np.ones((1, 32, 4, 30, 52), dtype=np.int16)
    z_hash = a.digest(z.tobytes())
    cases = []
    for seed in a.SEEDS:
        np.savez(path/f'fixed_{seed}.npz', image=fixed, vision=fixed)
        for j, w in enumerate(a.WORLDS):
            events.append(dict(stage='encode', seed=seed, world=w, initial=image_hash,
                               vision=image_hash, rgb=a.digest(w.encode()), z=z_hash,
                               last=a.digest(z[:, :, -1].tobytes()), seconds=1,
                               changed=[0]*4 + [j]*5 + [0]*4))
    events.append(dict(module='transformer/480p_i2v', dtype='torch.bfloat16'))
    for seed in a.SEEDS:
        sides = a.SIDES if seed % 2 else a.SIDES[::-1]
        for j, w in enumerate(a.WORLDS):
            info = dict(seed=seed, world=w)
            common = dict(**info, seconds=1, kv=h)
            events.append(dict(stage='write', **common, z=z_hash, noise=h, hidden=[h]*6))
            for side in sides:
                value = 0 if j == 0 else (.75 if side == a.SIDES[j-1] else .25)
                events.append(dict(stage='query', **common, side=side, **query(value)))
            if seed == a.SEEDS[0]:
                for side in reversed(sides):
                    events.append(dict(stage='reverse', **common, side=side, same=True))
            xs = {k: np.ones(shape, dtype=np.float32) for k, shape in a.SHAPES.items()}
            for k in ('write_27', 'left_27', 'right_27'):
                xs[k].flat[j] = 10
            dest = path / f'features_{seed}_{w}.npz'
            np.savez(dest, **xs)
            np.savez(path/f'input_{seed}_{w}.npz', z=z, **{k: xs[k] for k in ('rgb','vae','current')})
            events.append(dict(stage='saved', **info, digest=a.digest(dest.read_bytes()),
                               sizes={k: x.nbytes for k, x in xs.items()}, kv_unchanged=True))
            truth = {}
            arm = dict(update_ns=1, query_ns=2, digest=h, peak_payload_bytes=3, payload_bytes=2)
            for i, side in enumerate(a.SIDES, 1):
                truth[side] = dict(gap_m=-.2 if i == j else .5, state='PENETRATION' if i == j else 'FREE')
                arm[side] = dict(**truth[side], decision='REJECT' if i == j else 'UNKNOWN',
                                 missing=None, required=None)
            cases.append(dict(**info, truth=truth, v1=arm, v3=arm, dense=arm,
                              meta=dict(ticks=13, fps=24, depth_shape=[60, 80], near_x=.7, far_y=.45)))
    events.append(dict(stage='end', allocated=1, reserved=2))
    (path/'exit_code').write_text('0')
    for name, items in [('explicit', cases), ('events', events)]:
        (path/f'{name}.jsonl').write_text('\n'.join(map(json.dumps, items)))


class E402AnalysisTest(unittest.TestCase):
    def test_layout_exclusion_and_normalization(self):
        # Two opposing layouts. A held-out layout in its own training set would mask the swap.
        base = np.eye(3)
        pred, ranks = a.classify([base, base[[0, 2, 1]] * np.array([[3], [5], [11]])])
        np.testing.assert_array_equal(pred, [[0, 2, 1], [0, 2, 1]])
        np.testing.assert_array_equal(ranks, [0, 0])
        pred, ranks = a.classify(np.ones((3, 3, 4)))
        self.assertTrue(np.all(pred == 0) and np.all(ranks == .5))
        with self.assertRaises(ValueError):
            a.classify(np.zeros((3, 3, 4)))

    def test_inconsistent_norms(self):
        control = query(0)
        q = query(.25)
        q['delta']['output']['delta'] = .5
        with self.assertRaisesRegex(ValueError, 'symmetric delta'):
            a.audit_norms(q, control)
        q = query(.25)
        q['hashes'] = control['hashes']
        with self.assertRaisesRegex(ValueError, 'identical hash'):
            a.audit_norms(q, control)

    @patch.object(a, 'SEEDS', (101, 102, 103))
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            gpu = Path(folder)
            fixture(gpu)
            out = gpu/'analysis'
            a.analyze(gpu, gpu/'explicit.jsonl', out)
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['effects']['primary']['S']['ci95'], [.5, .5])
            self.assertEqual(summary['risk']['query_27']['PENETRATION']['FLAG'], 6)
            self.assertEqual(summary['risk']['dense']['FREE']['UNKNOWN'], 12)
            self.assertEqual(summary['probes']['write_27']['correct'], 9)
            self.assertEqual(summary['probes']['rgb_now']['correct'], 3)
            self.assertEqual(summary['cost']['query']['n'], 18)
            with self.assertRaises(FileExistsError):
                a.analyze(gpu, gpu/'explicit.jsonl', out)
            with (gpu/'features_101_L.npz').open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'feature SHA256'):
                a.audit_gpu(gpu)
            path = gpu/'events.jsonl'
            path.write_text('\n'.join(path.read_text().splitlines()[1:]))
            with self.assertRaisesRegex(ValueError, 'event order'):
                a.audit_gpu(gpu)

    def test_asymmetric_contrast_and_layer_cancellation(self):
        rows = {}
        for seed in a.SEEDS:
            for world in 'LR':
                for side in a.SIDES:
                    item = query(0.)
                    if side[0].upper() == world:
                        item['delta']['27']['delta'] = .75 if world == 'L' else .25
                    else:
                        item['delta']['33']['delta'] = .25 if world == 'L' else .75
                    rows[seed, world, side] = item
        effects, _ = a.effects(rows)
        self.assertEqual(effects['27']['S']['mean'], .5)
        self.assertEqual(effects['33']['S']['mean'], -.5)
        self.assertEqual(effects['primary']['S']['zero'], 12)
        self.assertEqual(effects['primary']['L']['mean'], .25)
        self.assertEqual(effects['primary']['R']['mean'], -.25)
