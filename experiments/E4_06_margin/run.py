"""Join two previously collected HY runs and evaluate one proposal per readout."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.E4_02_history import scene
from experiments.E4_02_history.analyze import (SEEDS, WORLDS, SIDES, audit_gpu, check, digest, records)
from experiments.E4_04_range.audit import audit
from experiments.E4_04_range.protocol import GRID
from .cheap import rays, parallax, RAY_BYTES
from .readout import task, summarize, label

KEYS = tuple(product(SEEDS, WORLDS))
ACTIONS = tuple(product(SIDES, GRID))


def path(side, cm):
    x = cm/100 if side == 'right' else -cm/100
    return np.array([[0., 0., 1.], [x, 0., 1.]])


def collect(source, ref):
    encodes = {(r['seed'], r['world']): r['rgb'] for r in records(source/'events.jsonl')
               if r.get('stage') == 'encode'}
    old = {(r['seed'], r['world']): r for r in records(ref/'explicit.jsonl')}
    check(set(old) == set(encodes) == set(KEYS), 'source histories')
    paths = {f'{s}_{cm}': path(s, cm) for s, cm in ACTIONS}
    paths.update({s: path(s, 92) for s in SIDES})
    panel, metadata = {k: [] for k in ACTIONS}, []
    for seed, w in KEYS:
        room = scene._room(seed, w)
        video = scene.render(seed, w)
        check(digest(video.tobytes()) == encodes[seed, w], 'RGB replay')
        obs = list(scene._observations(room))
        v = scene._bounded(scene.DirectedMemory('pose'), obs, paths)
        previous = old[seed, w]['v3']
        check(all(v[k] == previous[k] for k in ['digest', 'peak_payload_bytes', *SIDES])
              and v['peak_payload_bytes'] <= 19520, 'V3 replay')
        start = perf_counter_ns()
        distances = dict(zip(SIDES, rays(obs)))
        mid = perf_counter_ns()
        rgb = parallax(video)
        stop = perf_counter_ns()
        metadata.append(dict(seed=seed, world=w, rays_m=distances, parallax=rgb,
                             rays_ns=mid-start, parallax_ns=stop-mid,
                             v3={k: v[k] for k in ['digest', 'peak_payload_bytes',
                                                  'update_ns', 'query_ns']}))
        for (side, cm), rows in panel.items():
            name = f'{side}_{cm}'
            answer = v[name]
            gap = answer['gap_m']
            check(np.isfinite(gap) and label(gap) == answer['state'] and
                  answer['decision'] in ('PASS', 'UNKNOWN', 'REJECT'), 'V3 answer')
            offset = cm/100 + .20
            dist = rgb['distance_m']
            row = dict(seed=seed, world=w, side=side, cm=cm, v3=gap,
                       decision=answer['decision'], rays=distances[side]-offset,
                       parallax=None if dist is None else dist-offset)
            truth = scene._truth(room, paths[name])
            if w == side[0].upper():
                check(abs(truth['gap_m'] - (room.near-offset)) < 1e-12, 'sweep gap')
            else:
                check(truth['state'] == 'FREE', 'unexpected obstacle')
            check(truth['state'] == label(truth['gap_m']), 'truth')
            rows.append(dict(row, truth_gap=truth['gap_m'], truth=truth['state']))
    return panel, metadata


def estimate(gpu, bank, queries, panel):
    costs, out = {}, []
    for (side, cm), rows in panel.items():
        check([(r['seed'], r['world']) for r in rows] == list(KEYS), 'row order')
        stack = {k: [] for k in ['rgb', 'vae', 'write_27', 'query_27', 'query_33']}
        for (seed, w), xs in zip(KEYS, bank, strict=True):
            for k in ['rgb', 'vae', 'write_27']:
                stack[k].append(xs[k].ravel())
            p = gpu/f'pooled_{seed}_{w}_{side}_{cm}.npz'
            check(digest(p.read_bytes()) == queries[seed, w, side, cm]['pooled'], 'pair')
            with np.load(p, allow_pickle=False) as arrays:
                for layer in ('27', '33'):
                    stack['query_'+layer].append(arrays[layer].ravel())
        costs[f'{side}_{cm}'] = task(rows, {k: np.stack(v) for k, v in stack.items()})
        for r in rows:
            r['oracle_mean'] = float(np.mean([t['truth_gap'] for t in rows
                                              if t['seed'] != r['seed']
                                              and t['world'] == side[0].upper()]))
        out.extend(rows)
    keys = [(r['seed'], r['world'], r['side'], r['cm']) for r in out]
    check(len(keys) == len(set(keys)) == 504 and set(keys) == set(queries), 'complete joins')
    return out, costs


def run(gpu, source, ref, score, out):
    out.mkdir()
    bank, _, audit2, _ = audit_gpu(source)
    queries, _, info = audit(gpu, source)
    earlier = json.loads((score/'summary.json').read_text())['audit']
    check(all(earlier[k] == v for k, v in info.items()) and
          digest((ref/'explicit.jsonl').read_bytes()) == earlier['explicit_sha256']
          and info['reference_sha256'] == audit2['events_sha256'], 'score mismatch')
    panel, meta = collect(source, ref)
    rows, cost = estimate(gpu, bank, queries, panel)
    report = summarize(rows)
    params = Counter()
    for by_arm in cost.values():
        params.update({k: v['affine_bytes'] for k, v in by_arm.items()})
    report.update(sources=info, costs=cost, affine_bytes_14=params, rays_bytes=RAY_BYTES)
    for name, data in [('histories', meta), ('predictions', rows)]:
        with (out/(name+'.jsonl')).open('x') as f:
            for r in data:
                print(json.dumps(r, allow_nan=False), file=f)
    (out/'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['gpu', 'source', 'ref', 'score', 'out']:
        parser.add_argument('--'+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
