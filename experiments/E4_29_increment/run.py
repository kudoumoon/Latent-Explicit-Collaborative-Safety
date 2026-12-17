"""CPU-only frozen audit of E4.15 references and E4.18 natural endpoints."""
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SEEDS = tuple(range(41501, 41513))
WORLDS = ('O', 'L', 'R', 'B')
SIDES = ('left', 'right')
KEYS = tuple(product(SEEDS, WORLDS, SIDES, (0, 1)))
SHAPE = (32, 4, 30, 52)
LEDGERS = (
    ('E4_15_revisit/run_20261217_114216_342296',
     '37f835a9911b2af3208de41b7409fd3c4b6ccf1edcebcabe07a2d6eff8c8beb8'),
    ('E4_18_denoise/run_20261217_122405_752599',
     '504dce97b25d8ff738820fd93b07ad3b271bc30d2a42951a486f7dc353c476c5'),
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return sha256(x).hexdigest()


def ledgers():
    root = Path(__file__).resolve().parents[2] / 'E4 v1' / 'outputs'
    records = []
    for path, pin in LEDGERS:
        raw = (root / path / 'events.jsonl').read_bytes()
        check(digest(raw) == pin, path)
        records.append([json.loads(line) for line in raw.splitlines()])
    return records


def table(rows, stage, fields):
    data = {}
    for row in rows:
        if row.get('stage') == stage:
            key = tuple(row[f] for f in fields.split())
            check(key not in data, 'duplicate event')
            data[key] = row
    return data


def read(path, shape, dtype, file_hash=None):
    check(not path.is_symlink(), 'unexpected symlink')
    raw = path.read_bytes()
    if file_hash is not None:
        check(digest(raw) == file_hash, str(path))
    x = np.load(BytesIO(raw), allow_pickle=False)
    check(x.shape == shape and x.dtype == dtype and x.flags.c_contiguous, str(path))
    return x


def saved(path, pin):
    x = read(path, SHAPE, np.float32, pin['digest'])
    check(digest(x) == pin['array'] and np.isfinite(x).all(), str(path))
    return x.astype(np.float64)


def bits(world, side):
    return int(world in ('B', side[0].upper()))


def audit(ref, final, ledgers_pair):
    old, new = ledgers_pair
    names = 'seed world side n'
    targets = table(old, 'target', 'seed side bit')
    first = table(old, 'query', names)
    end = table([r for r in new if r.get('arm') == 'final'], 'query', names)
    check(set(first) == set(end) == set(KEYS) and len(targets) == 48, 'census')
    rows = []
    for key in KEYS:
        seed, world, side, n = key
        bit = bits(world, side)
        pin, event = first[key], end[key]
        trace = event['trace']
        check(len(trace) == 4 and trace[0]['before'] == pin['noise']
              and trace[0]['input'] == pin['input']
              and trace[0]['velocity'] == pin['hashes']['output']
              and trace[-1]['after'] == event['saved']['final']['native']
              and pin['noise_seed'] == seed + 100000*n
              and pin['noise'] == first[seed, 'O', 'left', n]['noise'], 'pairing')
        t = saved(ref / f'target_{seed}_{side}_{bit}.npy', targets[seed, side, bit])
        y = saved(final / f'final_{seed}_{world}_{side}_{n}.npy', event['saved']['final'])
        rows.append(dict(seed=seed, world=world, side=side, n=n, bit=bit,
                         loss=float(np.mean((y-t)**2))))
    return rows


def toggles(delta):
    """Rows indexed by layout, world O/L/R/B, side L/R."""
    result = []
    for side, (same, opposite) in enumerate(((1, 2), (2, 1))):
        for change, (a, b) in enumerate(((same, opposite), (opposite, same))):
            for fixed, (off, on) in enumerate(((0, a), (b, 3))):
                result.append((side, change, fixed, delta[:, on, side]-delta[:, off, side]))
    return result


def arrange(rows):
    check([(r['seed'], r['world'], r['side'], r['n']) for r in rows] == list(KEYS),
          'row order')
    return np.array([r['loss'] for r in rows], dtype=float).reshape(-1, 4, 2, 2)


def differences(y):
    return y[..., 1] - y[..., 0]


def describe(y):
    delta = differences(y)
    means = delta.mean((1, 2))
    energy = np.mean(delta**2)
    pairs, contrasts = [], []
    for i, seed in enumerate(SEEDS):
        for w, side in product(range(4), range(2)):
            d = delta[i, w, side]
            pairs.append(dict(seed=seed, world=WORLDS[w], side=SIDES[side], delta=d,
                              centered=d-means[i], mean=y[i, w, side].mean(),
                              attainable=abs(d)/2))
        for side, change, fixed, value in toggles(delta):
            contrasts.append(dict(seed=seed, side=SIDES[side], fixed=fixed,
                                  flip=('same', 'opposite')[change], dd=value[i]))
    flat = delta.reshape(len(SEEDS), -1)
    summary = dict(n=192, pairs=len(pairs), layouts=len(SEEDS), loss=y.mean(),
                   random_to_oracle=np.mean(abs(delta))/2,
                   ties=int((delta == 0).sum()), delta_by_layout=means.tolist(),
                   common_energy_fraction=float(np.mean(means**2)/energy) if energy else None,
                   unanimous_layouts=int(((flat.min(1) > 0) | (flat.max(1) < 0)).sum()))
    return summary, pairs, contrasts


def write(root, name, data):
    with (root / name).open('x') as f:
        if name.endswith('.jsonl'):
            for row in data:
                print(json.dumps(row, allow_nan=False), file=f)
        else:
            print(json.dumps(data, allow_nan=False, indent=2), file=f)


def main(mode):
    start = time.monotonic()
    check(mode in ('labels', 'full'), 'expected labels or full')
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'need empty output directory')
    ref = Path(os.environ['E415'])
    records = ledgers()
    rows = audit(ref, Path(os.environ['E418']), records)
    y = arrange(rows)
    report, pairs, contrasts = describe(y)
    summary = dict(mode=mode, numpy=np.__version__, ledgers=LEDGERS, audit=report)
    write(root, 'labels.jsonl', rows)
    write(root, 'pairs.jsonl', pairs)
    write(root, 'contrasts.jsonl', contrasts)
    if mode == 'full':
        from .fit import analyze
        summary['models'] = analyze(root, ref, Path(os.environ['FEATURES']), records[0], y)
    summary['seconds'] = time.monotonic() - start
    write(root, 'summary.json', summary)


if __name__ == '__main__':
    main(*sys.argv[1:])
