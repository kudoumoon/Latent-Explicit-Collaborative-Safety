"""Off-line D03 factorial contrasts from two immutable HY event streams."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import (
    LAYERS, SEEDS, SIDES, TARGETS, WORLDS, audit_norms, check, check_hash, digest, records,
)


PAIRS = ('LL', 'LR', 'RL', 'RR')
NATURAL = dict(LL='left', RR='right')
VISUAL_BYTES = 54 * 2 * 2 * 16 * 6240 * 128 * 2  # K/V, 2 branches, BF16


def read_run(path, *, crossed):
    """D01 input archives are audited upstream. Here recheck every event used in pairing."""
    check((path / 'exit_code').read_text().strip() == '0', 'failed or unfinished job')
    stream = iter(records(path / 'events.jsonl'))

    def take(stage, **kwargs):
        row = next(stream, None)
        check(row is not None and row.get('stage', 'module') == stage and
              all(row[k] == v for k, v in kwargs.items()), ('event order or mismatch', stage, kwargs))
        if stage in ('write', 'query', 'reverse', 'encode'):
            check(row['seconds'] > 0, 'time')
        return row

    start = take('start', seeds=list(SEEDS), layers=list(LAYERS))
    if crossed:
        check(start['pairs'] == list(PAIRS), 'pair list')
    encoded = {}
    if not crossed:
        take('module', module='vae', dtype='torch.float32')
        for seed in SEEDS:
            for w in WORLDS:
                encoded[seed, w] = take('encode', seed=seed, world=w)['z']
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16')
    writes, queries = {}, {}
    for seed in SEEDS:
        order = PAIRS if crossed else SIDES
        if seed % 2 == 0:
            order = order[::-1]
        for w in WORLDS:
            wr = take('write', seed=seed, world=w)
            writes[seed, w] = wr
            for h in (wr['z'], wr['noise'], wr['kv'], *wr['hidden']):
                check_hash(h)
            check(len(wr['hidden']) == len(LAYERS), 'hidden count')
            check(wr['noise'] == writes[seed, 'O']['noise'], 'unpaired noise')
            if crossed:
                check(wr['visual_bytes'] == VISUAL_BYTES, 'incomplete visual cache')
            else:
                check(wr['z'] == encoded[seed, w], 'D01 latent')
            for key in order:
                field = 'pair' if crossed else 'side'
                q = take('query', seed=seed, world=w, kv=wr['kv'], **{field: key})
                queries[seed, w, key] = q
                audit_norms(q, queries[seed, 'O', key])
            if not crossed:
                if seed == SEEDS[0]:
                    for side in reversed(order):
                        take('reverse', seed=seed, world=w, side=side, same=True, kv=wr['kv'])
                take('saved', seed=seed, world=w, kv_unchanged=True)
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'end')
    cost = dict(peak_allocated_bytes=end['allocated'], peak_reserved_bytes=end['reserved'],
                write_s=sum(r['seconds'] for r in writes.values()),
                query_s=sum(r['seconds'] for r in queries.values()))
    return writes, queries, cost, start


def audit(gpu, reference):
    base, originals, _, _ = read_run(reference, crossed=False)
    writes, queries, cost, start = read_run(gpu, crossed=True)
    reference_hash = digest((reference / 'events.jsonl').read_bytes())
    check(start['d01_events'] == reference_hash, 'D01 source hash')
    cost['visual_bytes'] = VISUAL_BYTES
    matched = 0
    for (seed, world), wr in writes.items():
        for field in ('noise', 'kv', 'hidden', 'z'):
            check(wr[field] == base[seed, world][field], ('D01 write', seed, world, field))
        for pair, side in NATURAL.items():
            old = originals[seed, world, side]
            new = queries[seed, world, pair]
            check(new['hashes'] == old['hashes'], ('natural hashes', seed, world, pair))
            for layer in TARGETS:
                for key in ('na', 'nb', 'diff', 'delta'):
                    check(math.isclose(new['delta'][layer][key], old['delta'][layer][key],
                                       rel_tol=1e-10), ('natural norms', seed, world, pair, layer))
            matched += 1
    check(matched == len(originals) == 6*len(SEEDS), 'natural count')
    report = dict(writes=len(writes), queries=len(queries), natural_matches=matched,
                  natural_tensor_matches=matched*len(TARGETS),
                  events_sha256=digest((gpu / 'events.jsonl').read_bytes()),
                  reference_sha256=reference_hash, gpu=start['gpu'], torch=start['torch'],
                  scope='Event hashes and norm identities. Raw query tensors are not archived.')
    return queries, report, cost


def contrasts(x):
    """x is layout x partition side (L,R) x pair (LL,LR,RL,RR).

    Sign each side toward the partition. The joint estimate is the two-side
    mean. Thus its S equals (D(LL)-D(RR))/2, in the same units as D01.
    """
    ll, lr, rl, rr = np.moveaxis(x * np.array([[1.], [-1.]]), -1, 0)
    s, t = ll - rr, lr - rl
    return dict(S=s, T=t, P=(s+t)/2, C=(s-t)/2,
                pose_at_code_L=ll-rl, pose_at_code_R=lr-rr,
                code_at_pose_L=ll-lr, code_at_pose_R=rl-rr)


def decision(primary):
    def direction(metric):
        low, high = primary['both'][metric]['ci95']
        left, right = (primary[w][metric]['mean'] for w in 'LR')
        if min(low, left, right) > 0:
            return 1
        if max(high, left, right) < 0:
            return -1
        return 0

    product = direction('S') * direction('T')
    return {1: 'pose', -1: 'code', 0: 'undetermined'}[product]


def effects(queries):
    cells, rows, summaries = [], [], {}
    draws = np.random.default_rng(403).integers(len(SEEDS), size=(10000, len(SEEDS)))

    def describe(values):
        samples = values[draws].mean(axis=1)
        return dict(mean=float(values.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                    positive=int((values > 0).sum()), negative=int((values < 0).sum()),
                    zero=int((values == 0).sum()))

    normalized, raw = {}, {}
    for layer in TARGETS:
        x = np.empty((len(SEEDS), 2, len(PAIRS)), dtype=np.float64)
        diff = np.empty_like(x)
        for i, seed in enumerate(SEEDS):
            for j, pair in enumerate(PAIRS):
                cell = dict(seed=seed, layer=layer, pair=pair)
                for k, w in enumerate('LR'):
                    logged = queries[seed, w, pair]['delta'][layer]
                    x[i, k, j] = logged['delta']
                    diff[i, k, j] = logged['diff']
                    for field in ('na', 'nb', 'diff', 'delta'):
                        cell[field + '_' + w] = logged[field]
                cell['D'] = x[i, 0, j] - x[i, 1, j]
                cell['D_raw'] = diff[i, 0, j] - diff[i, 1, j]
                cells.append(cell)
        normalized[layer] = contrasts(x)
        raw[layer] = contrasts(diff)
    normalized['primary'] = {k: (v + normalized['33'][k])/2 for k, v in normalized['27'].items()}
    for metric, by_layer in [('delta', normalized), ('diff', raw)]:
        summaries[metric] = {}
        for layer, data in by_layer.items():
            summary = {}
            for i, side in enumerate(('L', 'R', 'both')):
                values = {k: x[:, i] if i < 2 else x.mean(axis=1) for k, x in data.items()}
                summary[side] = {key: describe(v) for key, v in values.items()}
                for j, seed in enumerate(SEEDS):
                    rows.append(dict(seed=seed, metric=metric, layer=layer, side=side,
                                     **{k: v[j] for k, v in values.items()}))
            summaries[metric][layer] = summary
    return summaries, cells, rows


def analyze(gpu, reference, out):
    out.mkdir(parents=True, exist_ok=False)
    queries, verified, cost = audit(gpu, reference)
    summaries, cells, rows = effects(queries)
    report = dict(audit=verified, cost=cost, effects=summaries['delta'], raw=summaries['diff'],
                  larger_absolute_contrast=decision(summaries['delta']['primary']),
                  protocol=dict(primary='mean of layers 27 and 33 within layout',
                                bootstrap='10000 paired layout draws, default_rng(403), percentile',
                                pair='pose first, action code second',
                                signs='L side left minus right. R side right minus left. Both is mean.',
                                interpretation='Conflict diagnostics only. No safety or attention claim.'))
    for name, data in [('cells', cells), ('effects', rows)]:
        with (out / f'{name}.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'reference', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    analyze(**vars(parser.parse_args()))
