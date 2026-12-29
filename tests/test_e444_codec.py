"""End-to-end synthetic codec with NumPy stand-ins. No GPU or archived inputs."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from scripts.gpu_plan import profile

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, bits, digest
from experiments.E4_30_decode import score as old_score
from experiments.E4_34_prefix.score import estimate
from experiments.E4_44_codec_null import common, run, score


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def contiguous(self):
        return np.ascontiguousarray(self).view(Tensor)

    def numpy(self):
        return np.asarray(self)

    def float(self):
        return self.astype(np.float32)

    def permute(self, *axes):
        return self.transpose(axes)

    def clamp(self, low, high):
        return self.clip(low, high)


def save(folder, name, x):
    path = folder/name
    if path.exists():
        raise ValueError('repeat')
    np.save(path, x, allow_pickle=False)
    return digest(path.read_bytes())


def video(y):
    return ((y[0, :, 12:]/2 + .5).astype(np.float32).transpose(1, 2, 3, 0)
            .copy().view(np.ndarray))


def code(world, side):
    z = np.empty((1, 1, 8, 1, 1), dtype=np.uint16)
    z[:, :, :4] = WORLDS.index(world)+1
    z[:, :, 4:] = 0x4000 if bits(world, side) else 0x3f80
    return z.view(Tensor)


def decoded(value):
    y = np.full((1, 3, 29, 2, 3), -.5, dtype=np.float16)
    y[:, :, 13:] = value
    return y.view(Tensor)


class SyntheticCodec:
    def __init__(self):
        self.calls = []

    def encode(self, vae, x):
        self.side = SIDES[x[13, 0, 0, 0]]
        if len(x) != 29 or x[14:].any():
            raise ValueError('bad future')
        self.calls.append('encode')
        return code(WORLDS[x[4, 0, 0, 0]], self.side)

    def decode(self, vae, z):
        a = bits(WORLDS[int(z[0, 0, 0, 0, 0])-1], self.side)
        b = int(z[0, 0, 4, 0, 0] == 0x4000)
        self.calls.append((a, b))
        return decoded({(0, 1): .25, (1, 0): -.75, (1, 1): -.5}[a, b])

    store = staticmethod(save)


class CodecTests(TestCase):
    def setUp(self):
        for module in (common, run):
            patch = mock.patch.object(module, 'Z_SHAPE', (1, 8, 1, 1))
            patch.start()
            self.addCleanup(patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.capture, self.output, self.base = [self.path/n/'data' for n in ('gpu', 'score', 'old')]
        for root in (self.capture, self.output, self.base):
            root.mkdir(parents=True)
            (root.parent/'packages').write_text('synthetic')
        (self.output.parent/'timeout').write_text('600')
        (self.capture.parent/'commit').write_text('mock')
        (self.capture.parent/'exit').write_text('0')

    def test_prefix_future_and_native_rejects(self):
        key = common.GROUPS[0]
        origins = [dict(b=b, world=w, future_bit=0) for b, w in enumerate(('O', 'L'))]
        z = [code(w, 'left')[0].numpy() for w in ('O', 'L')]
        refs = {(key[0], w, 'left', None): dict(past=digest(x[:, :4].tobytes()), z=digest(x))
                for w, x in zip(('O', 'L'), z)}
        self.assertEqual(common.encoded(key, origins, z, refs)['r_l2'], 2.)
        for b, t, value in [(0, 7, 0x4000), (1, 0, 1), (1, 4, 0x7f80)]:
            altered = [x.copy() for x in z]
            altered[b][0, t] = value
            with self.assertRaises(ValueError):
                common.encoded(key, origins, altered, refs)

    def test_raw_sensor_must_match_independent_pins(self):
        x = np.zeros((1, 480, 832, 3), dtype=np.uint8)
        file = self.path/'clip.npz'
        np.savez(file, rgb=x)
        record = dict(file_sha256=digest(file.read_bytes()), rgb=digest(x),
                      first=digest(x[0]), last=digest(x[-1]))
        np.testing.assert_array_equal(common.sensor(file, 1, record), x)
        for k in record:
            with self.assertRaises(ValueError):
                common.sensor(file, 1, dict(record, **{k: 'wrong'}))

    def test_wrong_current_stops_before_splice(self):
        key = common.GROUPS[0]
        seed, side, _ = key
        future = np.zeros((17, 1), dtype=np.uint8)
        h0 = np.zeros((13, 1), dtype=np.uint8)
        h1 = np.ones_like(h0)
        record = dict(file_sha256='synthetic', rgb='mock', last='end')
        past = {(seed, w): record for w in ('O', 'L')}
        with (mock.patch.object(common, 'sensor', side_effect=[future, h0, h1]) as sensor,
              self.assertRaisesRegex(ValueError, 'discontinuous splice')):
            common.inputs(self.path, past, {(seed, side, 0): record}, key)
        self.assertEqual([c.args[0].name for c in sensor.call_args_list],
                         ['41501_left_0.npz', '41501_O.npz', '41501_L.npz'])

    def test_archive_guard(self):
        (self.capture.parent/'timeout').write_text('2400')
        env = dict(LECS_PARENT=str(os.getppid()), LECS_LIMIT_BYTES=str(profile('codec').allocator),
                   CUDA_VISIBLE_DEVICES='GPU-test', LECS_DEVICES='0=GPU-test')
        with (mock.patch.dict(os.environ, env),
              mock.patch.object(run.shutil, 'disk_usage', return_value=SimpleNamespace(free=common.BUDGET))):
            run.admission(self.capture)
            for k, v in [('LECS_PARENT', '0'), ('CUDA_VISIBLE_DEVICES', 'GPU-other'),
                         ('LECS_LIMIT_BYTES', '25')]:
                with mock.patch.dict(os.environ, {k: v}), self.assertRaises(ValueError):
                    run.admission(self.capture)
            (self.capture.parent/'timeout').write_text('2401')
            with self.assertRaises(ValueError):
                run.admission(self.capture)

    def make_inputs(self):
        panel = self.path/'panel'
        (panel/'future').mkdir(parents=True)
        sensors, entries, past, targets, controls, reference = {}, {}, {}, {}, {}, {}
        for seed, world in product(SEEDS, WORLDS):
            h = np.zeros((13, 2, 3, 3), dtype=np.uint8)
            h[4] = WORLDS.index(world)
            sensors[panel/'past'/f'{seed}_{world}.npz'] = h
            past[seed, world] = dict(file_sha256='history', rgb=digest(h), last=digest(h[-1]))
        for seed, side in product(SEEDS, SIDES):
            refs = []
            for bit in (0, 1):
                x = np.zeros((17, 2, 3, 3), dtype=np.uint8)
                x[1] = SIDES.index(side)
                x[7:10] = bit*255
                refs.append(x)
                path = panel/'future'/f'{seed}_{side}_{bit}.npz'
                np.savez(path, rgb=x)
                if bit == 0:
                    sensors[path] = x
                targets[seed, side, bit] = dict(file_sha256=digest(path.read_bytes()), rgb=digest(x))
            for world in WORLDS:
                pos = seed, world, side, None
                bit = bits(world, side)
                y = decoded(.5 if bit else -.5)
                arr = video(y)
                name = f'{seed}_{world}_{side}.npy'
                z = code(world, side)
                entries[pos] = dict(prefix=digest(y[:, :, :13].tobytes()), past=digest(z[:, :, :4].tobytes()),
                                    z=digest(z), dtype=str(y.dtype), file=name, rgb=digest(arr),
                                    y=digest(y), file_sha256=save(self.base, name, arr))
                controls[pos] = old_score.measure(arr, refs, old_score.template(refs), bit)
            for opposite, noise in product((0, 1), repeat=2):
                x = np.array([[-.5, .5], [-.5, .5]])
                reference[seed, side, opposite, noise] = dict(matrix=x.tolist(), **estimate(x))
        return panel, sensors, (past, targets, entries), (controls, reference)

    def test_synthetic_capture_seal_and_scoring(self):
        panel, sensors, src, archives = self.make_inputs()

        def log(**row):
            with (self.capture/'events.jsonl').open('a') as f:
                print(json.dumps(row), file=f)

        old = SimpleNamespace(log=log, digest=lambda t: digest(t.tobytes()))
        torch = SimpleNamespace(int16=np.int16, bfloat16=np.uint16,
                                cat=lambda xy, dim: np.concatenate(xy, axis=dim).view(Tensor),
                                cuda=SimpleNamespace(max_memory_reserved=lambda: 10,
                                                     max_memory_allocated=lambda: 9))
        codec = SyntheticCodec()
        env = dict(REV='mock', PANEL=str(panel), LECS_LIMIT_BYTES=str(profile('codec').allocator), E4_OUT=str(self.output),
                   DECODED=str(self.base), CODEC=str(self.capture), CUDA_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (mock.patch.dict(os.environ, env),
              mock.patch.object(common, 'sensor', side_effect=lambda p, n, r: sensors[p]) as sensor,
              mock.patch.object(score, 'sources', return_value=src),
              mock.patch.object(score, 'old_scores', return_value=archives),
              mock.patch.object(old_score, 'SHAPE', (17, 2, 3, 3)),
              redirect_stdout(StringIO())):
            log(module='vae', tensors=218, dtype='torch.float32')
            log(stage='begin', **common.NATIVE)
            run.capture(None, old, torch, codec, self.capture, panel, *src, time.monotonic())
            self.assertEqual(codec.calls, ['encode', 'encode', (0, 1), (1, 0), (1, 1)]*48)
            self.assertEqual(sensor.call_count, 144)
            os.environ['CODEC_PIN'] = digest((self.capture/'capture.json').read_bytes())
            score.main()
            result = json.loads((self.output/'summary.json').read_text())
            self.assertEqual(result['joint_count'], 48)
            self.assertTrue(result['decision']['same_pattern_at_reference_scale'])
            self.assertEqual(result['cells']['01']['positive'], 48)
            self.assertEqual(result['estimates']['p01_accuracy'][0], 0.)
            self.assertEqual(result['estimates']['natural_abs'][0], 0.)
            self.assertEqual(result['estimates']['roundtrip_accuracy'][0], 1.)
            items = list(map(json.loads, (self.output/'cells.jsonl').read_text().splitlines()))
            self.assertEqual(len(items), 192)
            self.assertEqual(sum(r['bit'] for r in items), 0)
            self.assertEqual(sum(r['reused'] for r in items), 48)
            path = self.capture/'z_41501_left_0_1.npy'
            altered = bytearray(path.read_bytes())
            altered[-1] ^= 1
            path.write_bytes(altered)
            second = self.output.parent/'fresh'
            second.mkdir()
            os.environ['E4_OUT'] = str(second)
            with (mock.patch.object(score, 'references') as refs,
                  self.assertRaisesRegex(ValueError, 'z_41501_left_0_1.npy')):
                score.main()
            refs.assert_not_called()
