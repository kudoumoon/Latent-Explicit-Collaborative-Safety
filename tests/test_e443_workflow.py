"""All inputs are in-memory synthetic fixtures. No archive readers are called."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, bits
from experiments.E4_30_decode.score import credit, template
from experiments.E4_34_prefix.score import estimate
from experiments.E4_43_spatial_template import run


class WorkflowTests(TestCase):
    def test_mocked_full_census(self):
        data, entries, crossed, scores, original = {}, {}, {}, {}, {}
        rng = np.random.default_rng(2443)
        for seed, side in product(SEEDS, SIDES):
            a = rng.integers(0, 256, (17, 6, 5, 3), dtype=np.uint8)
            b = a.copy()
            b[7:10, :, 1:4] = 255 - a[7:10, :, 1:4]
            data[seed, side] = (a, b)
            mask, off, on = template((a, b))
            pair_scores = []
            for bit in (0, 1):
                video = data[seed, side][bit].astype(np.float32) / np.float32(255)
                x = video[7:10][mask].astype(float)
                pair_scores.append(float(((x - off) ** 2).mean() - ((x - on) ** 2).mean()))
            for world, n in product(WORLDS, (0, 1, None)):
                bit = bits(world, side)
                key = seed, world, side, n
                entries[key] = {'array': data[seed, side][bit].astype(np.float32) / np.float32(255)}
                stage = 'natural' if n is not None else 'roundtrip'
                p = pair_scores[bit]
                scores[(stage, *key)] = dict(bit=bit, accuracy=credit((2 * bit - 1) * p),
                                           pixels=int(mask.sum()), p=p)
                if n is not None:
                    other = SIDES[1 - SIDES.index(side)]
                    opposite = bits(world, other)
                    source = run.worlds(side, opposite)[1 - bit]
                    crossed[key] = dict(source=source, array=(
                        data[seed, side][1 - bit].astype(np.float32) / np.float32(255)))
                    p_matrix = np.tile(pair_scores, (2, 1))
                    original[seed, side, opposite, n] = dict(matrix=p_matrix.tolist(), **estimate(p_matrix))
                else:
                    current = np.broadcast_to(a[0].astype(float) / 255, (*mask.shape, 3))[mask]
                    p = float(((current - off) ** 2).mean() - ((current - on) ** 2).mean())
                    scores[('current', *key)] = dict(bit=bit, accuracy=credit((2 * bit - 1) * p),
                                                   pixels=int(mask.sum()), p=p)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            environ = dict(DECODED=tmp, CROSSED=tmp, PANEL=tmp, E4_OUT=tmp, CUDA_VISIBLE_DEVICES='',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            with (mock.patch.dict(os.environ, environ),
                  mock.patch.object(run, 'sources', return_value=(entries, crossed, {}, scores,
                                                                  original, {})),
                  mock.patch.object(run, 'references', side_effect=lambda p, r, i, s: data[i, s]),
                  mock.patch.object(run, 'load_video', side_effect=lambda p, r: r['array']),
                  redirect_stdout(StringIO())):
                run.main()
            for stem, count in [('templates', 24), ('cells', 576), ('groups', 96),
                                ('controls', 96), ('cross', 384)]:
                self.assertEqual(len((root / (stem + '.jsonl')).read_text().splitlines()), count)
            summary = json.loads((root / 'summary.json').read_text())
            self.assertEqual(summary['original_434']['d']['wins'], 96)
            self.assertEqual(summary['original_434']['v']['ties'], 96)
            self.assertEqual(summary['original_d_nonpositive'], [])
            self.assertEqual(summary['undefined_k_draws'], 0)
            stats = list(map(json.loads, (root / 'stats.jsonl').read_text().splitlines()))
            for term in run.TERMS:
                self.assertEqual(next(r['n'] for r in stats if r['term'] == term
                                      and r['effect'] == 'roundtrip'), 48)
            self.assertLess(sum(f.stat().st_size for f in root.iterdir()), run.BUDGET)
