"""Synthetic event streams for the matched-return audit and paired scoring."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_02_movement import effects as d01
from experiments.E4_11_return import audit as a, scoring as s


SEEDS = (71, 72, 73, 74)


def norms(world, side, cm, final):
    # Specify the four long cases explicitly, independently of scoring order.
    long_cases = {('L', 'left', 62): 1, ('L', 'right', 18): 2,
                  ('R', 'left', 18): 3, ('R', 'right', 62): 4}
    strength = long_cases.get((world, side, cm), 0)
    result = {}
    for k in a.TARGETS:
        base = 2. if final else 10.
        inc = (.25 if k == '27' else .125) * strength
        diff = (1. + inc if final else 5. - inc) if world != 'O' else 0.
        result[k] = dict(na=base, nb=base, diff=diff, delta=diff/base)
    return result


def save(directory, rows):
    (directory/'exit_code').write_text('0\n')
    (directory/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


def fixture(reference, gpu):
    reference.mkdir()
    gpu.mkdir()
    start = dict(stage='start', seeds=SEEDS, layers=a.LAYERS, gpu='fixture', torch='fixture')
    module = dict(module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    h = a.digest(b'fixture')
    ref = [start, dict(module='vae', dtype='torch.float32')]
    ref.extend(dict(stage='encode', seed=i, world=w, z=h, seconds=1.)
               for i in SEEDS for w in 'OLR')
    ref.append(module)
    rows = [dict(start, grid=a.GRID, anchor=92), module]
    for i in SEEDS:
        order = a.SIDES if i % 2 else a.SIDES[::-1]
        for w in 'OLR':
            info = dict(seed=i, world=w, seconds=1., kv=a.digest(f'{i}:{w}'.encode()))
            wr = dict(stage='write', **info, z=h, hidden=[h]*6, noise=h)
            ref.append(wr)
            rows.append(dict(wr, visual_bytes=a.VISUAL_BYTES))
            for side in order:
                for cm in (62, 18, 92):
                    hashes = {k: a.digest(f'{w}:{side}:{cm}:{k}'.encode()) for k in a.TARGETS}
                    x = a.bf16_nearest(a.view(side, cm)[0, :, 0, 3]).tolist()
                    row = dict(**info, side=side, cm=cm, hashes=hashes, view_x=x,
                               code=a.codes(side, cm))
                    if cm == 92:
                        ref.append(dict(stage='query', **info, side=side, hashes=hashes,
                                        delta=norms(w, side, cm, False)))
                        rows.append(dict(stage='anchor', **row))
                    else:
                        if w != 'O' and cm == 18:
                            first = norms(w, side, 62, True)
                            second = norms(w, side, 18, True)
                            row['interaction'] = {k: abs(first[k]['diff'] - second[k]['diff'])
                                                  for k in a.TARGETS}
                        rows.append(dict(stage='query', **row, delta=norms(w, side, cm, False),
                                         final=norms(w, side, cm, True)))
            if i == SEEDS[0]:
                ref.extend(dict(stage='reverse', **info, same=True, side=side)
                           for side in order[::-1])
            ref.append(dict(stage='saved', seed=i, world=w, kv_unchanged=True))
    end = dict(stage='end', allocated=1, reserved=2)
    save(reference, ref + [end])
    rows[0]['d01_events'] = a.digest((reference/'events.jsonl').read_bytes())
    rows.append(end)
    save(gpu, rows)
    return rows


class ReturnScoreTests(unittest.TestCase):
    def setUp(self):
        for module in (s, a, d01):
            change = patch.object(module, 'SEEDS', SEEDS)
            change.start()
            self.addCleanup(change.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.gpu, self.out = (Path(tmp.name)/d for d in ('reference', 'gpu', 'out'))
        self.events = fixture(self.ref, self.gpu)

    def test_recount_and_orientations(self):
        a.analyze(self.gpu, self.ref, self.out)
        result = json.loads((self.out/'summary.json').read_text())
        self.assertEqual(result['audit']['anchor_tensor_matches'], len(SEEDS)*6*7)
        self.assertTrue(result['passed'])
        self.assertEqual(result['interaction']['27'], dict(min=.25, max=1., mean=.625, zero=0))
        final = result['effects']['final']['delta']['primary']
        for j, group in enumerate(('L_left', 'L_right', 'R_left', 'R_right'), start=1):
            self.assertEqual(final[group]['mean'], j * .09375)
            self.assertEqual(final[group]['positive'], len(SEEDS))
        np.testing.assert_allclose(final['both']['ci95'], [2.5*.09375]*2)
        self.assertEqual(result['effects']['final']['diff']['27']['L_left']['mean'], .25)
        self.assertLess(result['effects']['delta']['delta']['primary']['both']['mean'], 0.)
        with (self.out/'contrasts.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(SEEDS)*2*2*8*4)
        second = next(r for r in rows if r['wall'] == 'R' and r['side'] == 'left')
        self.assertEqual((second['toward'], second['long_first_cm']), ('second', '18'))
        with self.assertRaises(FileExistsError):
            a.analyze(self.gpu, self.ref, self.out)

    def test_zero_cell_blocks_positive_overall(self):
        queries, _ = a.audit(self.gpu, self.ref)
        for seed in SEEDS:
            queries[seed, 'R', 'left', 18]['final'] = queries[seed, 'R', 'left', 62]['final']
        result, _ = s.summarize(queries)
        primary = result['effects']['final']['delta']['primary']
        self.assertGreater(primary['both']['ci95'][0], 0)
        self.assertEqual(primary['R_left']['zero'], len(SEEDS))
        self.assertNotEqual(primary['toward_first']['mean'], primary['toward_second']['mean'])
        self.assertFalse(result['passed'])

    def test_draws_preserve_layout_pairing(self):
        queries, _ = a.audit(self.gpu, self.ref)
        for wall in 'LR':
            for side in a.SIDES:
                x, y = ((SEEDS[0], wall, side, cm) for cm in a.GRID)
                queries[x]['final'], queries[y]['final'] = queries[y]['final'], queries[x]['final']
        result, _ = s.summarize(queries)
        joint = result['effects']['final']['delta']['primary']['both']
        self.assertEqual(joint['negative'], 1)
        self.assertGreater(joint['mean'], 0)
        self.assertLess(joint['ci95'][0], 0)
        self.assertFalse(result['passed'])

    def test_interaction_validation(self):
        first, second = (next(row for row in self.events
                              if row.get('world') == 'L' and row.get('cm') == cm)
                         for cm in (62, 18))
        for value in (-1., float('inf'), float('nan'), 0., 3.):
            bad = dict(second, interaction=dict(second['interaction'], output=value))
            with self.assertRaisesRegex(ValueError, 'interaction'):
                a.check_interaction(bad, first)
        with self.assertRaisesRegex(ValueError, 'unexpected interaction'):
            a.check_interaction(second, None)
        del second['interaction']['27']
        with self.assertRaisesRegex(ValueError, 'interaction layers'):
            a.check_interaction(second, first)

    def test_bad_event_rejected(self):
        query = next(q for q in self.events if q.get('stage') == 'query' and q['world'] == 'L')
        anchor = next(q for q in self.events if q.get('stage') == 'anchor')
        for target, key, bad, message in [
            (query, 'view_x', [.248, -.072, 0., 0.], 'camera'),
            (query, 'code', [36]*4, 'action code'),
            (anchor['hashes'], '27', '0'*64, 'anchor mismatch'),
            (query, 'kv', '1'*64, 'unexpected event'),
            (query['final']['27'], 'delta', 0., 'symmetric delta'),
            (query['delta']['33'], 'nb', 11., 'symmetric delta'),
            (query['final'], 'output', dict(na=0., nb=0., delta=0., diff=0.), 'denominator'),
            (query['final'], '13', dict(na=11., nb=2., delta=20/13, diff=10.), 'slice exceeds'),
        ]:
            with self.subTest(message=message):
                original = target[key]
                target[key] = bad
                save(self.gpu, self.events)
                with self.assertRaisesRegex(ValueError, message):
                    a.audit(self.gpu, self.ref)
                target[key] = original
