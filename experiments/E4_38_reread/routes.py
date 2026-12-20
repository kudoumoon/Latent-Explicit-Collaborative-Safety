"""Geometry supplies a sparse list of addresses, never a wall label or RGB oracle."""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import SEEDS, check, digest, write

PRIOR = '6964d5535f99ed6c5ad9f2157a6c7a116d461bb7805d030bdb93f8fffa85ba2a'
ARMS = ('native', 'indexed', 'uniform', 'wrong', 'fixed8', 'fixed48', 'recent', 'random')
CELL = 30*52


def cases(seeds=SEEDS):
    for s in seeds:
        side = 'left' if s % 2 else 'right'
        for world in ('O', side[0].upper()):
            yield s, world, side


def signature(mode, pairs):
    return digest(json.dumps([mode, pairs], separators=(',', ':')).encode())


def derive(arm, cells):
    """Canonical targets and keys. Query index one is the commanded peak."""
    check(arm in ARMS, 'arm')
    if arm == 'native':
        return 'identity', []
    pairs = []
    for cell, tokens in cells:
        check(type(cell) is int and 0 <= cell < CELL and tokens == sorted(set(tokens))
              and tokens and all(type(t) is int and 0 <= t < CELL*4 for t in tokens), 'sources')
        if arm == 'recent':
            tokens = [t for t in tokens if t//CELL == tokens[-1]//CELL]
        elif arm == 'wrong':
            tokens = sorted(t//52*52+(t+26) % 52 for t in tokens)
        elif arm == 'random':
            g = np.random.default_rng([438, cell, *tokens])
            counts = Counter(t//CELL for t in tokens)
            tokens = sorted(time*CELL+int(t) for time, n in sorted(counts.items())
                            for t in g.choice(CELL, size=n, replace=False))
        pairs.append([cell+CELL, tokens])
    check([a for a, _ in pairs] == sorted(set(a for a, _ in pairs)), 'repeated target')
    if not pairs:
        return 'identity', []
    return ('uniform' if arm in ('recent', 'uniform') else 'qk'), pairs


def plans(row):
    known = {}
    for arm in ARMS:
        source = arm if arm in ('fixed8', 'fixed48') else 'indexed'
        mode, pairs = derive(arm, row['cells'][source])
        key = signature(mode, pairs)
        alias = known.get(key)
        if alias is not None:
            check(alias[1:] == (mode, pairs), 'operator collision')
        else:
            known[key] = (arm, mode, pairs)
        yield dict(arm=arm, source=source, mode=mode, pairs=pairs, operator=key,
                   alias=alias[0] if alias else None)


def read_requests():
    path = Path(os.environ['ROUTES'])
    check((path.parent.parent/'exit').read_text().strip() == '0', 'routes exit')
    body = path.read_bytes()
    check(digest(body) == os.environ['ROUTES_PIN'], 'routes identity')
    entries = list(map(json.loads, body.splitlines()))
    return {k: row for k, row in zip(cases(), entries, strict=True)
            if checked_key(k, row)}


def checked_key(key, row):
    check(key == (row['seed'], row['world'], row['side'])
          and set(row) == {'seed', 'world', 'side', 'cells'}
          and set(row['cells']) == {'indexed', 'fixed8', 'fixed48'}, 'request schema')
    return True


def prepare():
    from experiments.E4_37_ray_support.run import (DirectedMemory, b, choose, collect, frames, scene)
    out = Path(os.environ['E4_OUT'])
    check(not any(out.iterdir()), 'not empty')
    old = Path('docs/goal/E4_37/data/requests.jsonl').read_bytes()
    check(digest(old) == PRIOR, 'frozen requests')
    archived = {(r['seed'], r['world'], r['side']): r for r in map(json.loads, old.splitlines())}
    check(len(archived) == 96, 'old census')
    requests, details = [], []
    for seed, world, side in cases():
        start = time.monotonic()
        prior = archived[seed, world, side]
        history = frames(seed, world)
        memory = DirectedMemory('pose')
        audit = b._bounded(memory, history, {})
        snapshot = memory.snapshot()
        dx = float(scene.positions(side)[8])
        check(not snapshot.reason and snapshot.digest() == prior['snapshot'] == audit['digest']
              and prior['dx'] == dx, 'frozen command or snapshot')
        selected = choose(snapshot.surface, dx)
        raw, cells = {}, {}
        for source, ticks, ref in [('indexed', selected, 'indexed'), ('fixed8', [8], None),
                                   ('fixed48', [4, 8], 'fixed')]:
            before = time.monotonic_ns()
            info = collect(history, snapshot.surface, ticks, dx, False)
            elapsed = time.monotonic_ns()-before
            if ref is not None:
                check(info == {k: v for k, v in prior['arms'][ref].items() if k != 'elapsed_ns'},
                      'E4.37 address or ray drift')
            raw[source] = dict(ticks=ticks, seconds=elapsed/1e9, trace=info['trace'],
                               depth_bytes=info['bytes'], aux_bytes=info['aux_bytes'])
            cells[source] = [[r['cell'], r['tokens']] for r in info['cells']]
        check(memory.snapshot().digest() == audit['digest'], 'hypothetical write')
        row = dict(seed=seed, world=world, side=side, cells=cells)
        plan = [{k: v for k, v in op.items() if k != 'pairs'} | {'targets': len(op['pairs'])}
                for op in plans(row)]
        requests.append(row)
        details.append(dict(seed=seed, world=world, side=side, snapshot=audit['digest'], sources=raw,
                            operators=plan, seconds=time.monotonic()-start))
    check(len(requests) == 24, 'missing source')
    write(out, 'requests.jsonl', requests)
    write(out, 'cost.jsonl', details)
    seal = dict(prior=PRIOR, requests=digest((out/'requests.jsonl').read_bytes()),
                details=digest((out/'cost.jsonl').read_bytes()), numpy=np.__version__,
                requests_n=2*len(requests), added_shots=2*sum(
                    op['arm'] != 'native' and not op['alias'] for r in details for op in r['operators']))
    write(out, 'seal.json', seal)
    print(seal)


if __name__ == '__main__':
    prepare()
