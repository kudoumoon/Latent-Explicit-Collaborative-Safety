"""E4.02-D01 offline analysis. No HY dependencies and no training on held-out layouts."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np


SEEDS = tuple(range(40201, 40213))
WORLDS = 'OLR'
SIDES = ('left', 'right')
ARMS = ('v1', 'v3', 'dense')
LAYERS = (0, 13, 27, 33, 40, 53)
TARGETS = (*map(str, LAYERS), 'output')
SHAPES = dict(rgb=(13, 3, 6, 8), vae=(4, 32, 6, 8), current=(1, 32, 6, 8),
              rgb_now=(3, 6, 8), vae_last=(32, 6, 8))
SHAPES.update({f'{kind}_{i}': (4, 2, 2, 2048)
               for kind in ('write', 'k', 'v', *SIDES) for i in LAYERS})


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(data):
    return sha256(data).hexdigest()


def check_hash(value):
    check(re.fullmatch('[0-9a-f]{64}', value), 'invalid SHA256')


def records(path):
    def unique(items):
        row = dict(items)
        check(len(items) == len(row), 'duplicate JSON key')
        return row

    def finite(s):
        x = float(s)
        check(math.isfinite(x), 'nonfinite JSON')
        return x

    return [json.loads(line, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
            for line in path.read_text().splitlines()]


def audit_norms(query, control):
    """Raw Q isn't archived. Check the logged FP64 norm identities and hash equality."""
    check(set(query['delta']) == set(query['hashes']) == set(TARGETS), 'query layers')
    for layer in TARGETS:
        check_hash(query['hashes'][layer])
        d = query['delta'][layer]
        a, b, diff = d['na'], d['nb'], d['diff']
        check(min(a, b, diff) >= 0 and a + b > 0, 'norm sign or denominator')
        eps = 1e-10 * (a + b)
        check(abs(a-b) - eps <= diff <= a+b + eps, 'triangle inequality')
        check(math.isclose(d['delta'], 2*diff/(a+b), rel_tol=1e-12), 'symmetric delta')
        ref = control['delta'][layer]
        check(math.isclose(b, ref['na'], rel_tol=1e-10) and ref['diff'] == 0, 'O norm')
        # Signed zeros can differ in bytes. Equal hashes always imply zero distance.
        if query['hashes'][layer] == control['hashes'][layer]:
            check(diff == 0, 'identical hash with nonzero delta')


def features(gpu, encode, saved):
    seed, w = encode['seed'], encode['world']
    path = gpu / f'features_{seed}_{w}.npz'
    check(digest(path.read_bytes()) == saved['digest'], f'feature SHA256 {seed} {w}')
    with np.load(path, allow_pickle=False) as data:
        check(sorted(data.files) == sorted(SHAPES), 'feature set')
        xs = dict(data)
    for name, x in xs.items():
        check(x.shape == SHAPES[name] and x.dtype == np.float32 and np.isfinite(x).all(),
              (name, seed, w, 'shape, precision or finiteness'))
    check({k: x.nbytes for k, x in xs.items()} == saved['sizes'], 'feature sizes')
    with np.load(gpu / f'input_{seed}_{w}.npz', allow_pickle=False) as data:
        z = data['z']
        check(z.shape == (1, 32, 4, 30, 52) and z.dtype == np.int16, 'z format')
        check(digest(z.tobytes()) == encode['z'] and
              digest(z[:, :, -1].tobytes()) == encode['last'], 'latent digest')
        for name in ('current', 'rgb', 'vae'):
            check(np.array_equal(data[name], xs[name]), name)
    check(np.array_equal(xs['rgb'][0], xs['rgb_now']) and
          np.array_equal(xs['rgb'][-1], xs['rgb_now']) and
          np.array_equal(xs['vae'][-1], xs['vae_last']), 'current controls')
    return xs


def audit_gpu(gpu):
    check((gpu / 'exit_code').read_text().strip() == '0', 'GPU job incomplete or failed')
    events = records(gpu / 'events.jsonl')
    counts = Counter(e.get('stage', 'module') for e in events)
    stream = iter(events)

    def take(stage, **expected):
        event = next(stream, None)
        check(event is not None and event.get('stage', 'module') == stage
              and all(event[k] == v for k, v in expected.items()), (stage, expected, 'event order'))
        if stage in ('encode', 'query', 'write', 'reverse'):
            check(event['seconds'] > 0, 'elapsed time')
        return event

    start = take('start', seeds=list(SEEDS), layers=list(LAYERS))
    take('module', module='vae', dtype='torch.float32')
    encodes = {}
    for seed in SEEDS:
        with np.load(gpu / f'fixed_{seed}.npz', allow_pickle=False) as fixed:
            initial = digest(fixed['image'].tobytes())
            vision = digest(fixed['vision'].tobytes())
        for w in WORLDS:
            e = take('encode', seed=seed, world=w, initial=initial, vision=vision)
            area = e['changed']
            check(len(area) == 13 and all(0 <= x <= 480*416 for x in area)
                  and not any(area[i] for i in (0, 1, 11, 12)), 'changed pixels')
            check(not any(area) if w == 'O' else min(area[4], area[8]) > 0, 'exposure')
            check_hash(e['rgb'])
            encodes[seed, w] = e
        check(len({encodes[seed, w]['rgb'] for w in WORLDS}) == 3, 'RGB world hashes')
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16')
    queries, bank, hashes = {}, [], []
    for seed in SEEDS:
        sides = SIDES if seed % 2 else SIDES[::-1]
        for w in WORLDS:
            e = encodes[seed, w]
            wr = take('write', seed=seed, world=w, z=e['z'])
            for h in (wr['noise'], wr['kv'], *wr['hidden']):
                check_hash(h)
            check(len(wr['hidden']) == len(LAYERS), 'hidden count')
            if w == 'O':
                noise = wr['noise']
            check(wr['noise'] == noise, 'unpaired noise')
            for side in sides:
                q = take('query', seed=seed, world=w, side=side, kv=wr['kv'])
                queries[seed, w, side] = q
                audit_norms(q, queries[seed, 'O', side])
            if seed == SEEDS[0]:
                for side in reversed(sides):
                    take('reverse', seed=seed, world=w, side=side, same=True, kv=wr['kv'])
            saved = take('saved', seed=seed, world=w, kv_unchanged=True)
            xs = features(gpu, e, saved)
            if w == 'O':
                base = xs
            for name in ('rgb_now', 'current'):
                check(np.array_equal(base[name], xs[name]), f'unpaired {name}')
            bank.append(xs)
            hashes.append(dict(seed=seed, world=w, features=saved['digest']))
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'GPU end')
    n = len(SEEDS) * 3
    check(all(len(list(gpu.glob(f'{name}_*.npz'))) == expected
              for name, expected in [('fixed', len(SEEDS)), ('input', n), ('features', n)]),
          'unexpected archive counts')
    audit = dict(counts=dict(counts), gpu=start['gpu'], torch=start['torch'], hashes=hashes,
                 events_sha256=digest((gpu / 'events.jsonl').read_bytes()),
                 limitation='Raw query tensors not saved. Rechecked logged norm identities only.')
    cost = dict(peak_allocated_bytes=end['allocated'], peak_reserved_bytes=end['reserved'],
                feature_bytes={k: x.nbytes for k, x in bank[0].items()})
    for stage in ('encode', 'write', 'query', 'reverse'):
        times = [e['seconds'] for e in events if e.get('stage') == stage]
        cost[stage] = dict(n=len(times), total_s=sum(times), mean_s=float(np.mean(times)))
    cost['timing_scope'] = ('Encode includes rendering. Forward includes hooks and synchronization. '
                            'Offline hashing, pooling, scoring and loading excluded from forward.')
    return bank, queries, audit, cost


def classify(samples):
    """Layout x OLR x flattened feature. Each held-out decision is independent."""
    x = np.asarray(samples, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.all(norms > 0) and np.isfinite(norms).all(), 'invalid feature norm')
    x = x / norms
    pred, ranking = [], []
    for i, test in enumerate(x):
        centers = np.delete(x, i, axis=0).mean(axis=0)
        distances = np.linalg.norm(test[:, None] - centers[None], axis=-1)
        pred.append(distances.argmin(axis=1))
        margin = (test[1] - test[2]) @ (centers[1] - centers[2])
        ranking.append(.5 + .5 * np.sign(margin))
    return np.array(pred), np.array(ranking)


def readouts(bank):
    results, predictions, rows = {}, {}, []
    for name in SHAPES:
        x = np.stack([case[name] for case in bank]).reshape(len(SEEDS), 3, -1)
        pred, ranking = classify(x)
        predictions[name] = pred
        correct = (pred == np.arange(3))
        matrix = [np.bincount(col, minlength=3).tolist() for col in pred.T]
        results[name] = dict(confusion_OLR=matrix, accuracy=float(correct.mean()),
                             correct=int(correct.sum()), n=int(correct.size),
                             paired_LR=float(ranking.mean()))
        for seed, p, acc, rank in zip(SEEDS, pred, correct.mean(axis=1), ranking):
            rows.append(dict(seed=seed, feature=name, pred_O=WORLDS[p[0]], pred_L=WORLDS[p[1]],
                             pred_R=WORLDS[p[2]], accuracy=acc, paired_LR=rank))
    return results, predictions, rows


def effects(queries):
    draws = np.random.default_rng(402).integers(len(SEEDS), size=(10000, len(SEEDS)))

    def describe(values):
        v = np.array(values)
        lo, hi = np.percentile(v[draws].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(v.mean()), ci95=[float(lo), float(hi)],
                    positive=int((v > 0).sum()), zero=int((v == 0).sum()),
                    negative=int((v < 0).sum()))

    results, rows, contrasts = {}, [], {}
    for layer in TARGETS:
        per_layout = []
        for seed in SEEDS:
            pair = []
            for w, same in zip('LR', SIDES):
                other = SIDES[1 - SIDES.index(same)]
                a = queries[seed, w, same]['delta'][layer]
                b = queries[seed, w, other]['delta'][layer]
                change = a['delta'] - b['delta']
                pair.append(change)
                rows.append(dict(seed=seed, layer=layer, world=w, same_action=same,
                                 **{'same_' + k: a[k] for k in ('delta', 'diff', 'na', 'nb')},
                                 **{'other_' + k: b[k] for k in ('delta', 'diff', 'na', 'nb')},
                                 side_S=change))
            per_layout.append(pair)
            for row in rows[-2:]:
                row['layout_S'] = sum(pair)/2
        contrasts[layer] = np.array(per_layout)
    contrasts['primary'] = (contrasts['27'] + contrasts['33']) / 2
    for layer, pair in contrasts.items():
        s = pair.mean(axis=1)
        results[layer] = dict(S=describe(s), L=describe(pair[:, 0]), R=describe(pair[:, 1]),
                              per_seed_S=dict(zip(SEEDS, s.tolist())))
    return results, rows


def compare(path, predictions):
    data = records(path)
    indexed = {(r['seed'], r['world']): r for r in data}
    check(len(data) == len(indexed) and
          set(indexed) == {(seed, w) for seed in SEEDS for w in WORLDS}, 'geometry cases')
    shared = [name for name in predictions if not name.startswith(('left_', 'right_'))]
    actions = {name: (predictions[name],) * 2 for name in shared}
    for i in LAYERS:
        actions[f'query_{i}'] = tuple(predictions[f'{side}_{i}'] for side in SIDES)
    risk = {name: {state: Counter() for state in ('PENETRATION', 'FREE')}
            for name in (*actions, *ARMS)}
    rows = []
    for i, seed in enumerate(SEEDS):
        for j, w in enumerate(WORLDS):
            case = indexed[seed, w]
            meta = case['meta']
            check(meta == indexed[seed, 'O']['meta'] and meta['ticks'] == 13
                  and meta['fps'] == 24 and meta['depth_shape'] == [60, 80], 'geometry meta')
            for side_id, side in enumerate(SIDES, 1):
                truth = case['truth'][side]
                state = truth['state']
                check(state == ('PENETRATION' if j == side_id else 'FREE')
                      and (truth['gap_m'] < -.001 if j == side_id else truth['gap_m'] > .001),
                      'geometry truth')
                for name, per_side in actions.items():
                    flag = per_side[side_id - 1][i, j] == side_id
                    risk[name][state]['FLAG' if flag else 'UNFLAGGED'] += 1
                for arm in ARMS:
                    memory = case[arm]
                    ans = memory[side]
                    decision = ans['decision']
                    check(decision in ('REJECT', 'UNKNOWN', 'PASS'), 'geometry decision')
                    check(memory['peak_payload_bytes'] >= memory['payload_bytes'] >= 0 and
                          min(memory['query_ns'], memory['update_ns']) > 0, 'geometry cost')
                    if arm != 'dense':
                        check_hash(memory['digest'])
                    if ans['missing'] is not None:
                        check(0 <= ans['missing'] <= ans['required'], 'coverage counts')
                    risk[arm][state][decision] += 1
                    rows.append(dict(seed=seed, world=w, action=side, arm=arm,
                                     truth=state, truth_gap_m=truth['gap_m'],
                                     near_x=meta['near_x'], far_y=meta['far_y'],
                                     state=ans['state'], gap_m=ans['gap_m'], decision=decision,
                                     reason=ans.get('reason'), missing=ans['missing'],
                                     required=ans['required'], payload_bytes=memory['payload_bytes'],
                                     peak_payload_bytes=memory['peak_payload_bytes'],
                                     update_ns=memory['update_ns'], query_ns=memory['query_ns']))
    report = {}
    for name, outcomes in risk.items():
        keys = ('REJECT', 'UNKNOWN', 'PASS') if name in ARMS else ('FLAG', 'UNFLAGGED')
        report[name] = {}
        for state, n in [('PENETRATION', 2*len(SEEDS)), ('FREE', 4*len(SEEDS))]:
            counts = outcomes[state]
            check(sum(counts.values()) == n, 'risk denominator')
            report[name][state] = dict(n=n, **{k: counts[k] for k in keys})
    cost = {}
    for arm in ARMS:
        cost[arm] = {k: float(np.mean([r[arm][k] for r in data]))
                     for k in ('update_ns', 'query_ns', 'payload_bytes')}
        cost[arm]['max_peak_payload_bytes'] = max(r[arm]['peak_payload_bytes'] for r in data)
    cost['scope'] = ('Means per history for 13 updates and both queries together. '
                     'Times and payload repeated by action in explicit.csv. '
                     'Rendering and audit hashes excluded.')
    return report, rows, cost


def analyze(gpu, explicit, out):
    out.mkdir(parents=True, exist_ok=False)
    bank, queries, audit, cost = audit_gpu(gpu)
    probes, pred, probe_rows = readouts(bank)
    stats, effect_rows = effects(queries)
    risk, explicit_rows, cost['explicit'] = compare(explicit, pred)
    audit['explicit_sha256'] = digest(explicit.read_bytes())
    summary = dict(audit=audit, cost=cost, probes=probes, effects=stats, risk=risk,
                   protocol=dict(primary_probe='write_27', primary_effect='mean S at 27 and 33',
                                 bootstrap='10000 layouts resamples, default_rng(402), percentile',
                                 confusion='Rows true, columns predicted, both O/L/R',
                                 risk='Each query uses its matching side. UNFLAGGED is not PASS.'))
    for name, rows in [('effects', effect_rows), ('probes', probe_rows), ('explicit', explicit_rows)]:
        with (out / f'{name}.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'explicit', 'out'):
        cli.add_argument('--' + key, type=Path, required=True)
    analyze(**vars(cli.parse_args()))
