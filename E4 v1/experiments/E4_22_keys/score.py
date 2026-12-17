"""Audit the complete frozen panel before applying the preregistered gates."""
from collections import Counter
import csv
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import LAYERS, SEEDS, TARGETS, check, check_hash, records
from experiments.E4_22_keys.protocol import CELLS, MOV, TEMP, action_pairs

PAIRS = ('LL', 'LR', 'RL', 'RR')
SIDES = 'LR'
MID = ('27', '33')


def validate(x):
    d, n, dot = x['ref'], x['length'], x['dot']
    check(min(d, n) >= 0 and all(map(math.isfinite, (d, n, dot))), 'interaction lengths')
    if d == 0:
        check(x['cell'] != 'W' or n == 0, 'zero full reference')
        check(dot == 0 and x['p'] is None and x['e'] is None, 'undefined direction')
    else:
        p, e = x['p'], x['e']
        check(e >= 0 and math.isclose(p, dot/d**2, rel_tol=1e-10) and
              math.isclose(math.hypot(p, e)*d, n, rel_tol=1e-9), 'orthogonal residual')
        if x['cell'] == 'W':
            check(n == d and math.isclose(p, 1., rel_tol=1e-9) and e < 1e-9, 'full reference')


def audit(path):
    events = records(path)
    prior = records(Path(MOV)/'events.jsonl')
    refs = {(x['seed'], x['world'], x['pair']): x for x in prior if x.get('stage') == 'query'}
    writes = {(x['seed'], x['world'], x['kind']): x for x in records(Path(TEMP)/'events.jsonl')
              if x.get('stage') == 'write'}
    check(Counter(x.get('stage') for x in events) ==
          Counter({'start': 1, None: 1, 'patch': 1, 'query': 432, 'interaction': 1344,
                   'write': 60, 'verified': 12, 'end': 1}), 'incomplete panel')
    check(events[0]['seeds'] == list(SEEDS) and events[0]['layers'] == list(LAYERS)
          and events[0]['d01_events'] == prior[0]['d01_events'] and events[-1]['stage'] == 'end',
          'start/end')
    check(0 < events[-1]['allocated'] <= events[-1]['reserved'], 'memory peak')
    query, inter = {}, {}
    stream = iter(events[1:-1])
    module = next(stream)
    patch = next(stream)
    check(module['dtype'] == 'torch.bfloat16' and module['tensors'] == 1905 and
          patch['weight'] == [2048, 65, 1, 1, 1], 'model')
    for seed in SEEDS:
        for wall, kind in [('O', 'O'), ('L', 'W'), ('L', 'Z'), ('R', 'W'), ('R', 'Z')]:
            write = next(stream)
            for key, v in writes[seed, wall, kind].items():
                if key != 'seconds':
                    check(write[key] == v, ('write', key))
            mixed = ('J', 'K', 'V') if seed % 2 else ('V', 'K', 'J')
            for cell in (mixed if kind == 'Z' else (kind,)):
                for pair in (PAIRS if seed % 2 else PAIRS[::-1]):
                    x = next(stream)
                    key = (seed, wall, cell, pair)
                    check(x['stage'] == 'query' and (x['seed'], x['world'], x['cell'], x['pair']) == key
                          and set(x['hashes']) == set(x['delta']) == set(TARGETS), key)
                    if cell in ('W', 'O'):
                        ref = refs[seed, wall, pair]
                        check(x['hashes'] == ref['hashes'] and x['delta'] == ref['delta'], 'D03')
                    for layer, r in x['delta'].items():
                        check_hash(x['hashes'][layer])
                        a, b, d = r['na'], r['nb'], r['diff']
                        check(min(a, b, d) >= 0 and a+b > 0 and
                              math.isclose(2*d/(a+b), r['delta'], rel_tol=1e-12), 'norm')
                        if cell == 'O':
                            check(d == 0 and a == b, 'empty distance')
                        else:
                            baseline = query[seed, 'O', 'O', pair]
                            check(b == baseline['delta'][layer]['na'], 'baseline')
                            check(abs(a-b)-1e-8 <= d <= a+b+1e-8, 'distance bounds')
                            if x['hashes'][layer] == baseline['hashes'][layer]:
                                check(d == 0, 'identical query')
                    query[key] = x
                if cell == 'O':
                    continue
                for pose, layer in product(SIDES, TARGETS):
                    x = next(stream)
                    key = (seed, wall, cell, pose, layer)
                    check(x['stage'] == 'interaction' and
                          tuple(x[k] for k in ('seed', 'world', 'cell', 'pose', 'layer')) == key, key)
                    validate(x)
                    lo, hi = [query[seed, wall, cell, pair]['delta'][layer]['diff']
                              for pair in action_pairs(wall, pose)]
                    check(abs(lo-hi)-1e-8 <= x['length'] <= lo+hi+1e-8, 'triangle')
                    if cell != 'W':
                        check(x['ref'] == inter[seed, wall, 'W', pose, layer]['ref'], 'denominator')
                    inter[key] = x
        x = next(stream)
        check(x['stage'] == 'verified' and x['seed'] == seed and x['text'] == write['text'], 'source')
    check(next(stream, None) is None, 'extra rows')
    return query, inter


def signed(values, wall):
    sign = {'L': 1, 'R': -1}[wall]
    return sign*(values['LL']-values['RR']), sign*(values['LR']-values['RL'])


def stats(values, draws):
    # One vector entry per layout. Do not discard an undefined layout.
    values = np.asarray(values, dtype=float)
    check(values.shape == (12,), 'layout count')
    missing = int(np.isnan(values).sum())
    if missing:
        return dict(undefined=missing, mean=None, ci=None, positive=None, negative=None)
    dist = values[draws].mean(axis=1)
    return dict(undefined=0, mean=float(values.mean()), ci=np.quantile(dist, [.025, .975]).tolist(),
                positive=int((values > 0).sum()), negative=int((values < 0).sum()))


def collect(query, inter, layers):
    vectors = {}
    for cell in CELLS:
        for metric, suffix in [('delta', ''), ('diff', '_raw')]:
            st = [signed({pair: query[s, w, cell, pair]['delta'][l][metric] for pair in PAIRS}, w)
                  for s, w, l in product(SEEDS, SIDES, layers)]
            st = np.asarray(st).reshape(12, 2, len(layers), 2).mean(axis=2)
            for i, name in enumerate(('S', 'T')):
                vectors[cell+'_'+name+suffix] = st[:, :, i]
        for metric in ('p', 'e', 'dot', 'length'):
            values = [inter[s, w, cell, pose, l][metric]
                      for s, w, pose, l in product(SEEDS, SIDES, SIDES, layers)]
            vectors[cell+'_'+metric] = np.asarray(values, dtype=float).reshape(12, 2, 2, -1).mean(axis=3)
        vectors[cell+'_gap'] = vectors[cell+'_p'] - vectors[cell+'_e']
    for name in ('p', 'dot'):
        vectors['V-K_'+name] = vectors['V_'+name] - vectors['K_'+name]
    vectors['J-V-K_p'] = vectors['J_p'] - vectors['V_p'] - vectors['K_p']
    return vectors


def describe(arr, draws):
    out = stats(arr.reshape(12, -1).mean(axis=1), draws)
    out['wall'] = {w: stats(arr[:, i].reshape(12, -1).mean(axis=1), draws)
                   for i, w in enumerate(SIDES)}
    if arr.ndim == 3:
        out['cross'] = {w+p: stats(arr[:, i, j], draws)
                        for i, w in enumerate(SIDES) for j, p in enumerate(SIDES)}
    return out


def judgment(metrics):
    def passes(name, sign):
        entry = metrics[name]
        return bool(entry['ci'] and min(sign*v for v in entry['ci']) > 0 and
                    all(sign*r['mean'] > 0 for r in entry['wall'].values()))

    keep = {c: all(passes(c+'_'+k, -1 if k.startswith('T') else 1)
                   for k in ('S', 'T', 'S_raw', 'T_raw', 'p', 'gap')) for c in CELLS}
    chosen = None
    for cell, sign in [('V', 1), ('K', -1)]:
        if keep['J'] and keep[cell] and passes('V-K_p', sign) and all(
                x['mean'] is not None and x['mean']*sign > 0
                for name in ('V-K_p', 'V-K_dot') for x in metrics[name]['cross'].values()):
            chosen = cell
    return dict(retention_checks=keep, attribution=chosen)


def score(path, dest):
    query, inter = audit(path)
    draws = np.random.default_rng(422).integers(12, size=(10000, 12))
    with (Path(MOV)/'effects.csv').open() as handle:
        ref = {(int(x['seed']), x['layer'], x['side']): x for x in csv.DictReader(handle)
               if x['metric'] == 'delta'}
    results = {}
    cases = []
    for name in (*TARGETS, 'mid'):
        layers = MID if name == 'mid' else (name,)
        vectors = collect(query, inter, layers)
        for i, seed in enumerate(SEEDS):
            row = dict(seed=seed, layer=name)
            for key, x in vectors.items():
                v = x[i].mean()
                row[key] = float(v) if np.isfinite(v) else None
            cases.append(row)
            if name != 'mid':
                for j, wall in enumerate(SIDES):
                    for k in ('S', 'T'):
                        check(math.isclose(vectors['W_'+k][i, j], float(ref[seed, name, wall][k]),
                                           rel_tol=1e-10, abs_tol=1e-12), 'D03 effects')
        results[name] = {key: describe(arr, draws) for key, arr in vectors.items()}
    counts = {}
    for layer, cell in product(TARGETS, CELLS):
        rows = [x for x in inter.values() if x['cell'] == cell and x['layer'] == layer]
        counts[layer+'_'+cell] = dict(total=len(rows), undefined=sum(x['p'] is None for x in rows),
                                       orthogonal=sum(x['p'] is not None and x['e'] > abs(x['p'])
                                                      for x in rows))
    report = dict(decision=judgment(results['mid']), layers=results, residuals=counts,
                  checks=dict(queries=len(query), interactions=len(inter), anchors=144, tensors=1008))
    dest.mkdir()
    for name, info in [('summary', report), ('layouts', cases)]:
        with (dest/(name+'.json')).open('x') as handle:
            print(json.dumps(info, indent=2, allow_nan=False), file=handle)


if __name__ == '__main__':
    score(*map(Path, sys.argv[1:]))
