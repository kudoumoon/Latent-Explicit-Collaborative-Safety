"""Independent CPU scorer for the sealed video and matched round-trip ledgers."""
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import (KEYS, SEEDS, SIDES, WORLDS, bits, check, digest,
                                              ledgers, read, table, write)

SHAPE = (17, 480, 832, 3)
PEAK = slice(7, 10)


def references(panel, records, seed, side):
    refs = []
    for bit in (0, 1):
        data = (panel/'future'/f'{seed}_{side}_{bit}.npz').read_bytes()
        pin = records[seed, side, bit]
        check(digest(data) == pin['file_sha256'], 'reference file')
        with np.load(BytesIO(data), allow_pickle=False) as f:
            check(f.files == ['rgb'], 'archive')
            rgb = f['rgb']
        check(rgb.shape == SHAPE and rgb.dtype == np.uint8
              and digest(rgb.tobytes()) == pin['rgb'], 'reference RGB')
        refs.append(rgb)
    check(np.array_equal(refs[0][0], refs[1][0]), 'current mismatch')
    return refs


def template(refs):
    a, b = (z[PEAK] for z in refs)
    mask = (a != b).any(axis=-1)
    check(mask.reshape(3, -1).any(1).all(), 'empty template frame')
    return mask, a[mask].astype(float)/255, b[mask].astype(float)/255


def measure(video, refs, spec, bit):
    mask, a, b = spec
    x = video[PEAK][mask].astype(float)
    errors = [float(np.mean((x-ref)**2)) for ref in (a, b)]
    p = errors[0]-errors[1]
    per_frame = [float(np.mean((y.astype(float)-r.astype(float)/255)**2))
                 for y, r in zip(video, refs[bit], strict=True)]
    check(np.isfinite(per_frame).all() and np.isfinite(p), 'invalid error')
    return dict(p=p, mse_off=errors[0], mse_on=errors[1], bit=bit, pixels=int(mask.sum()),
                accuracy=credit(p*(2*bit-1)), mse=float(np.mean(per_frame)), first=per_frame[0],
                future_mse=float(np.mean(per_frame[1:])), per_frame=per_frame)


def credit(value):
    return .5 if value == 0 else float(value > 0)


def paired(records, side):
    result = []
    idx = SIDES.index(side)
    for change, swap in [('same', idx), ('opposite', 1-idx)]:
        for fixed, (off, on) in enumerate((('O', WORLDS[1+swap]), (WORLDS[2-swap], 'B'))):
            d = records[on]['p']-records[off]['p']
            result.append(dict(change=change, fixed=fixed, off=off, on=on, diff=d, rank=credit(d)))
    return result


def load_capture(folder):
    check((folder.parent/'exit').read_text().strip() == '0', 'capture exit')
    raw = (folder/'capture.json').read_bytes()
    check(digest(raw) == os.environ['CAPTURE_PIN'], 'capture summary')
    pins = json.loads(raw)
    check(pins['clips'] == 288 and len(list(folder.glob('*.npy'))) == 288, 'directory census')
    events = list(map(json.loads, (folder/'events.jsonl').read_bytes().splitlines()))
    check(events[-1] == dict(stage='end', **pins), 'missing end')
    rows, prefixes = {}, {}
    stages = [e.get('stage') for e in events if e.get('stage') in ('natural', 'roundtrip', 'sealed')]
    check(stages == ['natural']*192+['sealed']+['roundtrip']*96+['sealed'], 'sealing order')
    for stage, expected in [('natural', KEYS), ('roundtrip', product(SEEDS, WORLDS, SIDES, [None]))]:
        body = (folder/(stage+'.jsonl')).read_bytes()
        check(digest(body) == pins[stage], 'manifest')
        entries = list(map(json.loads, body.splitlines()))
        check(entries == [e for e in events if e.get('stage') == stage], 'events')
        for key, row in zip(expected, entries, strict=True):
            stem = '_'.join(map(str, key))
            check(tuple(row[k] for k in ('seed', 'world', 'side', 'n')) == key and
                  row['file'] == f'{stage}_{stem}.npy', 'key or path')
            check(prefixes.setdefault(key[:2], row['prefix']) == row['prefix'], 'prefix drift')
            rows[key] = row
    return rows, pins


def load_video(folder, row):
    arr = read(folder/row['file'], SHAPE, np.float32, row['file_sha256'])
    check(digest(arr) == row['rgb'] and 0 <= arr.min() <= arr.max() <= 1, 'clip values')
    return arr


def summarize(rows, contrasts, stage, draws):
    stats = []
    for seed in SEEDS:
        sub = [v for v in rows if v['seed'] == seed and v['stage'] == stage]
        changes = [v for v in contrasts if v['seed'] == seed and v['stage'] == stage]
        by_type = {c: np.array([r['diff'] for r in changes if r['change'] == c])
                   for c in ('same', 'opposite')}
        quota = 16 if stage == 'natural' else 8
        check(len(sub) == len(changes) == quota and
              all(len(v) == quota//2 for v in by_type.values()), 'layout quota')
        record = {k: float(np.mean([r[k] for r in sub])) for k in
                  ('accuracy', 'mse', 'first', 'future_mse')}
        for bit in (0, 1):
            vals = [r['accuracy'] for r in sub if r['bit'] == bit]
            check(len(vals) == quota//2, 'bit balance')
            record[f'accuracy_{bit}'] = float(np.mean(vals))
        for k, values in by_type.items():
            record[k+'_rank'] = float(np.mean([credit(v) for v in values]))
            record[k+'_abs'] = float(np.mean(abs(values)))
            record[k+'_mean'] = float(values.mean())
        stats.append(record)
    out = {}
    for k in stats[0]:
        values = np.array([r[k] for r in stats])
        out[k] = [float(values.mean()), *np.percentile(values[draws].mean(1), [2.5, 97.5]).tolist()]
    sub = [v for v in contrasts if v['stage'] == stage and v['change'] == 'same']
    out.update(layouts=[dict(seed=s, **r) for s, r in zip(SEEDS, stats, strict=True)],
               pairs=len(sub), wins=sum(v['diff'] > 0 for v in sub), ties=sum(v['diff'] == 0 for v in sub),
               worst_rank_layouts=[s for s, r in zip(SEEDS, stats)
                                   if r['same_rank'] == min(v['same_rank'] for v in stats)])
    return out


def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(not any(root.iterdir()), 'empty output')
    folder = Path(os.environ['DECODED'])
    entries, pins = load_capture(folder)
    records = table(ledgers()[0], 'target', 'seed side bit')
    panel = Path(os.environ['PANEL'])
    rows, pairs = [], []
    for seed, side in product(SEEDS, SIDES):
        refs = references(panel, records, seed, side)
        spec = template(refs)
        baseline = np.broadcast_to(refs[0][0].astype(float)/255, SHAPE)
        for stage, n in [('natural', 0), ('natural', 1), ('roundtrip', None), ('current', None)]:
            scores = {}
            for world in WORLDS:
                key = seed, world, side, n
                video = baseline if stage == 'current' else load_video(folder, entries[key])
                score = measure(video, refs, spec, bits(world, side))
                scores[world] = score
                rows.append(dict(seed=seed, world=world, side=side, stage=stage, n=n, **score))
                del video
            for row in paired(scores, side):
                pairs.append(dict(seed=seed, side=side, stage=stage, n=n, **row))
        print(seed, side, len(rows), flush=True)
    write(root, 'scores.jsonl', rows)
    write(root, 'pairs.jsonl', pairs)
    draws = np.random.default_rng(430).integers(12, size=(10000, 12))
    report = {arm: summarize(rows, pairs, arm, draws) for arm in ('natural', 'roundtrip', 'current')}
    calibration = report['roundtrip']
    gate = calibration['accuracy'][0] >= .90 and calibration['same_rank'][0] >= .90
    rank = report['natural']['same_rank']
    report.update(calibrated=gate, detectable=(rank[0] >= .60 and rank[1] > .50) if gate else None,
                  capture=pins, draws=10000, seed=430, numpy=np.__version__, seconds=time.monotonic()-start)
    write(root, 'summary.json', report)


if __name__ == '__main__':
    main()
