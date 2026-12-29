"""Small synthetic BF16 fixtures. No model, GPU, panel or archived clips."""
from contextlib import nullcontext
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.E4_38_reread import decode as d
from experiments.E4_38_reread.routes import ARMS, cases, plans


def directory(root):
    folder = root/'data'
    folder.mkdir(parents=True)
    (root/'exit').write_text('0')
    return folder


def seal(folder, rows):
    path = folder/'generations.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary = dict(generations=d.digest(path.read_bytes()), rows=len(rows),
                   endpoints=sum(r['alias'] is None for r in rows), shard=int(folder.parent.name),
                   routes=os.environ['ROUTES_PIN'], prompt_hash=['text'])
    (folder/'seal.json').write_text(json.dumps(summary))
    events = [dict(stage='write'), *rows, dict(stage='end', **summary)]
    (folder/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in events))
    return str(folder), d.digest((folder/'seal.json').read_bytes())


class DecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.features = directory(self.root/'features')
        routes = directory(self.root/'routes')
        self.past = np.array([[0x3f80, 0x4000], [0x4040, 0x4080]], dtype=np.uint16)
        self.end = np.array([[-0., .5], [-2., 0.]], dtype=np.float32)
        packed = np.array([[0x8000, 0x3f00], [0xc000, 0]], dtype=np.uint16)
        self.z = np.concatenate((self.past, packed), axis=1)
        path = self.root/'example.npy'
        np.save(path, self.end, allow_pickle=False)
        pin = dict(dtype='torch.bfloat16', native=d.digest(packed), array=d.digest(self.end),
                   digest=d.digest(path.read_bytes()))
        self.trace = [dict(i=i, t=4-i, before=str(i), input='input', velocity='output',
                           velocity_dtype='torch.bfloat16', integrated='value',
                           after=pin['native'] if i == 3 else str(i+1)) for i in range(4)]
        initial = [dict(stage='encode', seed=s, world=w, z=d.digest(self.past))
                   for s, w in product(d.SEEDS, 'OLRB')]
        hashes = {'0': 'a', '13': 'b', '27': 'c', 'output': 'output'}
        later, self.natural = [], {}
        for key in d.KEYS:
            row = dict(zip(d.FIELDS[:4], key), stage='query')
            initial.append(dict(row, noise='0', input='input', hashes=hashes))
            later.append(dict(row, arm='final', trace=self.trace, saved={'final': pin}))
            self.natural[key] = dict(past=d.digest(self.past), z=d.digest(self.z))
        initial.append(dict(stage='end', prompt_hash=['text']))
        self.requests = {}
        for s, w, side in cases():
            np.save(self.features/f'vae_{s}_{w}.npy', self.past, allow_pickle=False)
            cells = [] if w == 'O' else [[3, [4, 5]]]
            self.requests[s, w, side] = dict(seed=s, world=w, side=side,
                                             cells=dict(indexed=cells, fixed8=cells, fixed48=[]))
        d.write(routes, 'requests.jsonl', self.requests.values())
        path = routes/'requests.jsonl'
        for p in (patch.object(d, 'SHAPE', self.past.shape),
                  patch.object(d, 'ledgers', return_value=(initial, later)),
                  patch.dict(os.environ, FEATURES=str(self.features), ROUTES=str(path),
                             ROUTES_PIN=d.digest(path.read_bytes()))):
            p.start()
            self.addCleanup(p.stop)
        self.shards = []
        for i in range(6):
            folder = directory(self.root/str(i))
            rows = []
            for case in cases(d.SEEDS[2*i:2*i+2]):
                for n, op in product((0, 1), plans(self.requests[case])):
                    key = *case, n, op['arm']
                    row = dict(zip(d.FIELDS, key), stage='generation', operator=op['operator'],
                               alias=op['alias'])
                    if op['alias'] is None:
                        name = 'final_'+'_'.join(map(str, key))+'.npy'
                        np.save(folder/name, self.end, allow_pickle=False)
                        row.update(file=name, trace=self.trace, saved={'final': pin}, hashes=hashes)
                    rows.append(row)
            self.shards.append(seal(folder, rows))

    def test_both_partitions_only_decode_new_roots(self):
        for part in (0, 1):
            shards = self.shards[3*part:3*part+3][::-1]
            jobs = d.prepare(str(part), shards, self.natural)
            expected = [(*c, n, a) for c, n, a in product(
                cases(d.SEEDS[6*part:6*part+6]), (0, 1), ARMS)]
            self.assertEqual([tuple(r[k] for k in d.FIELDS) for r, _, _ in jobs], expected)
            self.assertEqual(len(jobs), 192)
            self.assertEqual(sum(z is not None for _, z, _ in jobs), 48)
            for row, z, natural in jobs:
                self.assertEqual(set(row), set(d.FIELDS) | {'alias'})
                if row['arm'] == 'native' or row['alias'] is not None:
                    self.assertIsNone(z)
                else:
                    self.assertTrue(np.array_equal(z, self.z))
                    self.assertEqual(d.digest(z), natural['z'])

    def test_shard_coverage_and_seals(self):
        for shards in (self.shards[:2], self.shards[:2]+self.shards[:1], self.shards[1:4],
                       self.shards[:2]+[(self.shards[2][0], 'bad')]):
            with self.assertRaises(ValueError):
                d.prepare('0', shards, self.natural)
        folder = Path(self.shards[0][0])
        (folder/'events.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'generation events'):
            d.prepare('0', self.shards[:3], self.natural)

    def test_log_and_seal_with_toy_decoder(self):
        root, source = (directory(self.root/key) for key in ('output', 'capture'))
        for folder in (root, source):
            (folder.parent/'packages').write_text('toy')
        runtime = Mock()
        runtime.torch.no_grad.return_value = nullcontext()
        runtime.torch.__version__ = 'toy'
        runtime.torch.cuda.max_memory_allocated.return_value = 0
        runtime.torch.cuda.max_memory_reserved.return_value = 0
        vae = runtime.old.load_vae.return_value
        vae.config.scaling_factor, vae.config.shift_factor = 1.03682, None
        vae.use_spatial_tiling = vae.use_temporal_tiling = False

        def save(folder, model, row, z, original):
            self.assertIs(model, vae)
            self.assertIsNone(row['alias'])
            self.assertNotEqual(row['arm'], 'native')
            name = 'video_'+'_'.join(str(row[k]) for k in d.FIELDS)+'.npy'
            np.save(folder/name, z, allow_pickle=False)
            return dict(file=name, file_sha256=d.digest((folder/name).read_bytes()))

        with patch.dict(os.environ, E4_OUT=str(root), DECODED=str(source), CAPTURE_PIN='toy',
                        E438_SHARDS=json.dumps(self.shards[:3])), \
                patch.dict('sys.modules', {'experiments.E4_30_decode.run': runtime}), \
                patch.object(d, 'load_capture', return_value=(self.natural, {})), \
                patch.object(d, 'save_video', side_effect=save), \
                patch.object(d.shutil, 'disk_usage', return_value=Mock(free=45*2**30)):
            d.main('0')
        body = (root/'videos.jsonl').read_bytes()
        summary = json.loads((root/'seal.json').read_bytes())
        self.assertEqual((summary['rows'], summary['clips'], summary['videos']), (192, 48, d.digest(body)))
        logs = [c.kwargs for c in runtime.old.log.call_args_list]
        self.assertEqual(logs[1:-1], [dict(stage='video', **json.loads(r)) for r in body.splitlines()])
        self.assertEqual(logs[-1], dict(stage='end', **summary))

    def test_resealed_tampering_detected_against_independent_sources(self):
        folder = Path(self.shards[0][0])
        records = list(map(json.loads, (folder/'generations.jsonl').read_text().splitlines()))
        for change, reason in (('alias', 'generation request'), ('operator', 'generation request'),
                               ('velocity', 'native replay'), ('before', 'trace chain'),
                               ('0', 'first step'), ('27', 'native replay')):
            rows = deepcopy(records)
            if change in ('alias', 'operator'):
                rows[1][change] = 'wrong'
            elif change in ('0', '27'):
                rows[0]['hashes'][change] = 'wrong'
            else:
                rows[0]['trace'][1][change] = 'wrong'
            shards = [seal(folder, rows), *self.shards[1:3]]
            with self.assertRaisesRegex(ValueError, reason):
                d.prepare('0', shards, self.natural)

    def test_reject_wrong_past_or_unrepresentable_fp32(self):
        self.natural[41501, 'O', 'left', 0]['z'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'E4.30 natural input'):
            d.prepare('0', self.shards[:3], self.natural)
        folder = Path(self.shards[0][0])
        row = next(r for r in map(json.loads, (folder/'generations.jsonl').read_text().splitlines())
                   if r['arm'] == 'indexed' and r['alias'] is None)
        key = tuple(row[k] for k in d.FIELDS)
        first, final = d.ledgers()
        query = d.table(first, 'query', 'seed world side n')[key[:4]]
        ref = d.table(final, 'query', 'seed world side n')[key[:4]]
        for value in (np.float32(.50000006), np.inf, np.nan):
            self.end[0, 1] = value
            path = folder/row['file']
            np.save(path, self.end, allow_pickle=False)
            row['saved']['final'].update(digest=d.digest(path.read_bytes()), array=d.digest(self.end))
            with self.assertRaisesRegex(ValueError, 'endpoint precision'):
                d.endpoint(folder, row, key, query, ref)
