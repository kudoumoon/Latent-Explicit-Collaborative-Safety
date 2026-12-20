"""Factorial effects of a decoder prefix and an untouched four-step endpoint."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import (KEYS, SEEDS, SIDES, WORLDS, bits, check,
                                              digest, ledgers, table, write)
from experiments.E4_30_decode.score import (credit, load_capture, load_video, measure, references,
                                            template)
from .pair import toggle


def estimate(values):
    d0, d1 = values[0, 1]-values[0, 0], values[1, 1]-values[1, 0]
    v0, v1 = values[1, 0]-values[0, 0], values[1, 1]-values[0, 1]
    d, v = (d0+d1)/2, (v0+v1)/2
    natural = values[1, 1]-values[0, 0]
    check(abs(d+v-natural) <= 1e-12 and abs((d1-d0)-(v1-v0)) <= 1e-12, 'identity')
    return dict(d0=float(d0), d1=float(d1), v0=float(v0), v1=float(v1), d=float(d),
                v=float(v), interaction=float(d1-d0), natural=float(natural),
                reversal=bool(d0*d1 < 0))


def bootstrap(rows):
    check(len(rows) == 96, 'groups')
    draws = np.random.default_rng(434).integers(12, size=(10000, 12))

    def stats(x):
        avg = x.mean(1)
        return [float(avg.mean()), *np.percentile(avg[draws].mean(1), [2.5, 97.5]).tolist()]

    result = {}
    for key in ('d0', 'd1', 'v0', 'v1', 'd', 'v', 'natural', 'interaction'):
        x = np.array([[r[key] for r in rows if r['seed'] == s] for s in SEEDS])
        check(x.shape == (12, 8) and np.isfinite(x).all(), 'quota')
        rank = np.where(x == 0, .5, x > 0)
        result[key] = dict(mean=stats(x), magnitude=stats(abs(x)), rank=stats(rank),
                           layout_rank=rank.mean(1).tolist(), layout_mean=x.mean(1).tolist(),
                           wins=int((x > 0).sum()), ties=int((x == 0).sum()))
    return result


def crossed(folder, entries):
    check((folder.parent/'exit').read_text().strip() == '0', 'crossed exit')
    raw = (folder/'capture.json').read_bytes()
    check(digest(raw) == os.environ['CROSS_PIN'], 'capture pin')
    pins = json.loads(raw)
    body = (folder/'crossed.jsonl').read_bytes()
    check(digest(body) == pins['crossed'] and pins['clips'] == len(list(folder.glob('*.npy'))) == 192,
          'crossed ledger')
    events = list(map(json.loads, (folder/'events.jsonl').read_bytes().splitlines()))
    manifest = list(map(json.loads, body.splitlines()))
    check(events[-1] == dict(stage='end', **pins)
          and manifest == [e for e in events if e.get('stage') == 'crossed'], 'events')
    by_key = {}
    for key, row in zip(KEYS, manifest, strict=True):
        seed, w, side, n = key
        source = toggle(w, side)
        other = SIDES[1-SIDES.index(side)]
        check(tuple(row[k] for k in ('seed', 'world', 'side', 'n')) == key and
              row['source'] == source and row['a'] == bits(w, side) and
              row['b'] == bits(source, side) and row['opposite'] == bits(w, other)
              and row['file'] == f'crossed_{seed}_{w}_{side}_{n}.npy', 'crossed key')
        a, b = entries[key], entries[seed, source, side, n]
        check(row['past'] == a['past'] and row['prefix'] == a['prefix'] and row['dtype'] == a['dtype']
              and row['natural_a'] == a['z'] and row['natural_b'] == b['z'], 'path drift')
        by_key[key] = row
    return by_key, pins


def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(not any(root.iterdir()), 'output')
    natural = Path(os.environ['DECODED'])
    changed = Path(os.environ['CROSSED'])
    for name in ('packages',):
        check((natural.parent/name).read_bytes() == (changed.parent/name).read_bytes(),
              'dependency versions')
    for folder in (natural, changed):
        check('NVIDIA RTX 5880 Ada Generation' in (folder.parent/'devices').read_text(), 'GPU type')
    entries, pins = load_capture(natural)
    alternate, cross = crossed(changed, entries)
    source = Path(os.environ['E430_SCORED'])
    check((source.parent/'exit').read_text().strip() == '0', 'E4.30 scoring')
    summary = (source/'summary.json').read_bytes()
    check(digest(summary) == os.environ['SCORE_PIN'], 'calibration integrity')
    report = json.loads(summary)
    check(pins == report['capture'], 'calibration lineage')
    rows = list(map(json.loads, (source/'scores.jsonl').read_bytes().splitlines()))
    scores = table([r for r in rows if r['stage'] == 'natural'], 'natural', 'seed world side n')
    check(set(scores) == set(KEYS), 'natural score census')
    records = table(ledgers()[0], 'target', 'seed side bit')
    groups, temporal = [], []
    for seed, side in product(SEEDS, SIDES):
        refs = references(Path(os.environ['PANEL']), records, seed, side)
        spec = template(refs)
        other = SIDES[1-SIDES.index(side)]
        for fixed, n in product((0, 1), (0, 1)):
            group = dict(seed=seed, side=side, opposite=fixed, n=n)
            p = np.empty((2, 2))
            for b in (0, 1):
                w, = [w for w in WORLDS if bits(w, side) == b and bits(w, other) == fixed]
                key = seed, w, side, n
                x = load_video(natural, entries[key])
                y = load_video(changed, alternate[seed, toggle(w, side), side, n])
                p[b, b] = measure(x, refs, spec, b)['p']
                check(p[b, b] == scores[key]['p'], 'natural score drift')
                p[1-b, b] = measure(y, refs, spec, b)['p']
                delta = np.abs(x-y)
                temporal.append(dict(**group, b=b, mean=delta.mean((1, 2, 3), dtype=float).tolist(),
                                     maximum=delta.max((1, 2, 3)).tolist()))
                del delta, x, y
            groups.append(dict(**group, matrix=p.tolist(), **estimate(p)))
        print(seed, side, len(groups), flush=True)
    write(root, 'groups.jsonl', groups)
    write(root, 'temporal.jsonl', temporal)
    stats = bootstrap(groups)
    rank = stats['d']['rank']
    gate = report['calibrated']
    positive = rank[0] >= .60 and rank[1] > .5 and min(stats[k]['rank'][0] for k in ('d0', 'd1')) > .5
    result = dict(stats=stats, calibrated=gate, directional=positive if gate else None,
                  reversals=sum(r['reversal'] for r in groups), crossed=cross,
                  mae=np.mean([r['mean'] for r in temporal], axis=0).tolist(),
                  maximum=np.max([r['maximum'] for r in temporal], axis=0).tolist(),
                  seed=434, seconds=time.monotonic()-start)
    write(root, 'summary.json', result)


if __name__ == '__main__':
    main()
