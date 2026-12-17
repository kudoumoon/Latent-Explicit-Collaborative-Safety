"""Verify the factorial panel before any contrasts. Reproducible from public files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_26_remap.scene import SEEDS, SIGNS, CELLS, PAIRS, DIRECTIONS, camera, check

LAYERS = ('0', '13', '27', '33', '40', '53', 'output')
PRIMARY = ('27', '33')


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_camera(row, mode):
    view, codes = camera(row['s'], row['d'], mode)
    # Positive or negative round-to-nearest even, FP32 to BF16.
    bits = view[:, :3, 3].astype(np.float32).view(np.uint32)
    exact = ((bits+0x7fff+((bits >> 16) & 1)) & 0xffff0000).astype(np.uint32).view(np.float32)
    check(row['code'] == codes and np.array_equal(exact, row['view']), 'view or codes')


def audit(path):
    check((path/'exit_code').read_text().strip() == '0', 'job failed')
    events = read(path/'events.jsonl')
    geometry = read(path/'geometry.jsonl')
    start = events[0]
    check(start['stage'] == 'start' and start['seeds'] == list(SEEDS)
          and list(map(str, start['layers'])) == list(LAYERS[:-1])
          and events[-1]['stage'] == 'end', 'trace')
    check(start['geometry'] == sha256((path/'geometry.jsonl').read_bytes()).hexdigest(), 'geometry')
    check([r for r in events if 'stage' not in r] == [
        dict(module='vae', tensors=218, dtype='torch.float32'),
        dict(module='transformer/480p_i2v', tensors=1905, dtype='torch.bfloat16')], 'native model')
    counts = Counter(r.get('stage') for r in events if 'stage' in r)
    check(counts == dict(start=1, encode=84, write=168, query=336, reverse=28,
                         verified=12, end=1) and len(geometry) == 168, 'cardinality')
    videos = {(r['seed'], r['offset']): r for r in events if r.get('stage') == 'encode'}
    geo = {(r['seed'], r['s'], r['d'], r['a']): r for r in geometry}
    check(len(videos) == 84 and len(geo) == 168, 'duplicate')
    stream = iter(r for r in events if r.get('stage') in ('write', 'query', 'reverse', 'verified'))
    data = {}
    for seed in SEEDS:
        anchor = videos[seed, 0]
        signatures = set()
        order = ('left', 'right') if seed % 2 else ('right', 'left')
        for s in (SIGNS if seed % 2 else SIGNS[::-1]):
            for d, a in CELLS:
                key = seed, s, d, a
                g = geo[key]
                v = videos[seed, s*a]
                frames = v['frames']
                check(v['rgb'] == g['rgb'] and v['vision'] == anchor['vision']
                      and v['initial'] == anchor['initial'] and len(frames) == 13
                      and frames[:4] == frames[8:4:-1] and frames[8:] == [anchor['frames'][0]]*5
                      and (frames[4] != anchor['frames'][4]) == bool(a), 'video')
                if not a:
                    check(g['minimum_gap'] > 0, 'empty clearance')
                if a:
                    check(g['history_lower_m'] > 0 and min(g['gaps'].values()) > 0
                          and np.isclose(g['current_m'], s*(a-d)/100)
                          and g['current_m']*(g['gaps']['left']-g['gaps']['right']) > 0,
                          'clearance')
                w = next(stream)
                check(w['stage'] == 'write' and tuple(w[k] for k in ('seed', 's', 'd', 'a')) == key
                      and w['z'] == v['z'] and w['bytes'] == 5520752640
                      and len(w['hidden']) == 6, 'write')
                signatures.add((w['target'], w['text']))
                check_camera(w, 'write')
                for i, side in enumerate(order+(order[::-1] if seed == SEEDS[0] else ())):
                    q = next(stream)
                    check(tuple(q[k] for k in ('seed', 's', 'd', 'a')) == key and q['side'] == side
                          and set(q['hashes']) == set(LAYERS), 'query fields')
                    check_camera(q, side)
                    if i >= 2:
                        check(q['stage'] == 'reverse' and data[key, side]['hashes'] == q['hashes'],
                              'inverse order')
                        continue
                    check(q['stage'] == 'query' and set(q['delta']) == set(LAYERS), 'query')
                    data[key, side] = q
                    for layer, r in q['delta'].items():
                        b = data[(seed, s, d, 0), side]['delta'][layer]
                        check(r['nb'] == b['na'] and min(r['na'], r['nb']) > 0 and r['diff'] >= 0
                              and abs(r['na']-r['nb']) <= r['diff']+1e-9*(r['na']+r['nb'])
                              and r['diff'] <= (1+1e-9)*(r['na']+r['nb'])
                              and np.isfinite(list(r.values())).all() and (a or r['diff'] == 0)
                              and r['delta'] == 2*r['diff']/(r['na']+r['nb']), 'paired distance')
        last = next(stream)
        check(last['stage'] == 'verified' and last['seed'] == seed and len(signatures) == 1,
              'layout end')
    check(next(stream, None) is None, 'unexpected row')
    meta = dict(counts=counts, measured_correct=sum(g['current_m']*g['measured_m'] > 0
                for g in geometry if g['a']), target_count=sum(bool(g['a']) for g in geometry),
                minimum_gap=min(min(g['gaps'].values()) for g in geometry if g['a']),
                times={name: sum(r['seconds'] for r in events if r.get('stage') == name)
                       for name in ('encode', 'write', 'query', 'reverse')}, memory=events[-1])
    return data, meta


def contrast(data, measure, layer):
    # seed, pair type, aligned/crossed, old side
    def effect(seed, d, a, s):
        key = seed, s, d, a
        return s*sum(sign*data[key, name]['delta'][layer][measure]
                     for name, sign in DIRECTIONS.items())
    return np.array([[[[effect(seed, d, a, s) for s in SIGNS] for d, a in cells]
                      for cells in PAIRS.values()] for seed in SEEDS])


def describe(x, draw):
    def stats(y):
        low, high = np.percentile(y[draw].mean(1), [2.5, 97.5])
        return dict(mean=float(y.mean()), low=float(low), high=float(high),
                    positive=int(sum(y > 0)), negative=int(sum(y < 0)))
    out = {}
    for i, name in enumerate(PAIRS):
        y = x[:, i]
        z = y.mean(-1)
        values = {}
        for label, r in [('aligned', y[:, 0]), ('crossed', y[:, 1]), ('drop', y[:, 0]-y[:, 1])]:
            values[label] = dict(pool=stats(r.mean(-1)), left=stats(r[:, 0]), right=stats(r[:, 1]))
        values['flips'] = int(sum((z[:, 0] > 0) & (z[:, 1] < 0)))
        values['both_sides_flip'] = int(sum(((y[:, 0] > 0) & (y[:, 1] < 0)).all(-1)))
        out[name] = values
    return out


def decide(main, raw):
    def passed(name, cell, sign):
        m = main[name][cell]
        return (min(sign*m['pool']['low'], sign*m['pool']['high']) > 0
                and min(sign*m[k]['mean'] for k in ('left', 'right')) > 0
                and min(sign*raw[layer][name][cell]['pool']['mean'] for layer in PRIMARY) > 0)
    groups = {}
    for name in PAIRS:
        verdict = 'unresolved'
        if passed(name, 'aligned', 1):
            if passed(name, 'crossed', -1):
                verdict = 'flip'
            if passed(name, 'crossed', 1):
                verdict = 'old_or_last'
        groups[name] = verdict
    return dict(**groups, joint=groups['I'] if groups['I'] == groups['P'] else 'unresolved')


def score(path, output):
    data, meta = audit(path)
    draw = np.random.default_rng(426).integers(0, len(SEEDS), size=(10000, len(SEEDS)))
    arrays = {k: {l: contrast(data, k, l) for l in LAYERS} for k in ('delta', 'diff')}
    main = (arrays['delta']['27']+arrays['delta']['33'])/2
    stats = {k: {l: describe(x, draw) for l, x in layers.items()} for k, layers in arrays.items()}
    stats['primary'] = describe(main, draw)
    stats['decision'] = decide(stats['primary'], stats['diff'])
    stats['audit'] = meta
    stats['primary_all_four_flips'] = int(sum(((main[:, :, 0] > 0)
                                              & (main[:, :, 1] < 0)).all((1, 2))))
    values = dict(seeds=SEEDS, pairs=list(PAIRS), conditions=['aligned', 'crossed'], sides=SIGNS,
                  primary=main.tolist(), **{k: {l: x.tolist() for l, x in layers.items()}
                                            for k, layers in arrays.items()})
    output.mkdir()
    for name, obj in [('layouts', values), ('summary', stats)]:
        with (output/(name+'.json')).open('x') as f:
            print(json.dumps(obj, allow_nan=False, indent=2), file=f)


if __name__ == '__main__':
    score(Path(sys.argv[1]), Path(sys.argv[2]))
