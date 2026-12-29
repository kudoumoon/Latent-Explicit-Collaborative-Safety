"""Availability of distinct history tokens for actions. No learned model or generation."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_27_binding.bind import DirectedMemory, frames, check_rays, b, scene
from experiments.E4_29_increment.run import (SEEDS, SIDES, WORLDS, bits, check, digest,
                                              ledgers, table, write)
from experiments.E4_30_decode.score import references
from wms.revisit_support import proposal

PIN = '9f9dfb81323d09b67e032d30fca132882c453a7c7f3ad03bc7df9ff8fce2678d'


def make_requests(archive, events):
    check(digest(archive) == PIN, 'address ledger')
    rows = list(map(json.loads, archive.splitlines()))
    queries = table(events, 'query', 'seed world side n')
    writes = table(events, 'write', 'seed world')
    snapshots, commands = {}, []
    for row, key in zip(rows, product(SEEDS, WORLDS), strict=True):
        seed, world = key
        check((row['seed'], row['world']) == key, 'history order')
        history = frames(seed, world)
        memory = DirectedMemory('pose')
        audit = b._bounded(memory, history, {})
        snap = memory.snapshot()
        check(audit['digest'] == snap.digest() == row['digest'] and not snap.reason, 'fingerprint')
        grid, _ = check_rays(snap, history)
        check(len(grid) == row['surfaces'] and len(np.unique(grid, axis=0)) == row['unique_tokens'],
              'source projection')
        check(writes[key]['view_z'] == [0, .2099609375, .2099609375, 0], 'past poses')
        snapshots[key] = snap
        for side in SIDES:
            positions = scene.positions(side)[4::4]
            sign = 1 if side == 'left' else -1
            expected = [sign*.091796875, sign*.18359375, sign*.091796875, 0]
            check(np.array_equal(positions, -sign*np.array([.23, .46, .23, 0])), 'poses')
            for n in (0, 1):
                event = queries[seed, world, side, n]
                check(event['view_x'] == expected and event['code'] ==
                      ([36, 36, 27, 27] if side == 'left' else [27, 27, 36, 36]), 'HY command')
            cells = proposal(snap.surface, positions)
            check(cells[0] == cells[2] and not cells[3], 'revisit symmetry')
            commands.append(dict(seed=seed, world=world, side=side, snapshot=snap.digest(),
                                 ticks=[4, 8, 12, 16], dx=positions.tolist(), cells=cells))
    for row in reversed(commands):
        snap = snapshots[row['seed'], row['world']]
        again = proposal(snap.surface, row['dx'])
        check(json.dumps(again) == json.dumps(row['cells']) and row['snapshot'] == snap.digest(),
              'mutation or order effect')
    return commands


def coverage(row, weights):
    n = int(weights.sum())
    check(weights.shape == (1560,) and n > 0, 'reference')
    report = {k: row[k] for k in ('seed', 'world', 'side')}
    report.update(bit=bits(row['world'], row['side']), pixels=n,
                  affected=int((weights > 0).sum()), hit=[len(c) for c in row['cells']])
    for field in ('tokens', 'direct', 'times'):
        counts = np.zeros(1560, dtype=int)
        for cell in row['cells'][1]:
            counts[cell['cell']] = len(cell[field])
        many = counts >= 2
        matched = int(np.count_nonzero(many & (weights > 0)))
        count = int(weights[many].sum())
        report[field] = dict(multi=matched, covered=count, fraction=count/n,
                             zero=int(weights[counts == 0].sum()), one=int(weights[counts == 1].sum()),
                             enough=matched >= 2 and 10*count >= n)
    return report


def summarize(rows):
    draws = np.random.default_rng(433).integers(12, size=(10000, 12))
    out = {}
    for bit in (0, 1):
        items = [[r for r in rows if r['seed'] == s and r['bit'] == bit] for s in SEEDS]
        check(all(len(v) == 4 for v in items), 'layout quota')
        entry = {}
        for field in ('tokens', 'direct', 'times'):
            valid = [s for s, group in zip(SEEDS, items) if all(r[field]['enough'] for r in group)]
            values = np.array([[r[field]['fraction'] for r in group] for group in items])
            avg = values.mean(1)
            entry[field] = dict(qualified=valid, layouts=avg.tolist(), mean=float(avg.mean()),
                                ci95=np.percentile(avg[draws].mean(1), [2.5, 97.5]).tolist(),
                                worst=SEEDS[int(avg.argmin())], minimum=float(values.min()),
                                zero=int((values == 0.).sum()))
        out['wall' if bit else 'open'] = entry
    out['support_gate'] = len(out['wall']['tokens']['qualified']) >= 8
    return out


def main():
    start = time.monotonic()
    out = Path(os.environ['E4_OUT'])
    check(not any(out.iterdir()), 'empty output')
    events = ledgers()[0]
    commands = make_requests(Path(os.environ['ADDRESSES']).read_bytes(),
                             [x for x in events if x.get('stage') in ('write', 'query')])
    write(out, 'requests.jsonl', commands)
    body = (out/'requests.jsonl').read_bytes()
    pin = digest(body)
    write(out, 'seal.json', dict(sha256=pin, count=len(commands), addresses=PIN))
    print('sealed', pin, flush=True)
    # First access to evaluation RGB. Never used to construct the sparse maps.
    sources = table(events, 'target', 'seed side bit')
    weights = {}
    for seed, side in product(SEEDS, SIDES):
        off, on = references(Path(os.environ['PANEL']), sources, seed, side)
        changed = (off[8] != on[8]).any(2)
        weights[seed, side] = changed.reshape(30, 16, 52, 16).sum((1, 3)).ravel()
    results = [coverage(v, weights[v['seed'], v['side']]) for v in map(json.loads, body.splitlines())]
    write(out, 'coverage.jsonl', results)
    report = summarize(results)
    check(pin == digest((out/'requests.jsonl').read_bytes()), 'request drift')
    report.update(seconds=time.monotonic()-start, requests=pin, numpy=np.__version__)
    write(out, 'summary.json', report)


if __name__ == '__main__':
    main()
