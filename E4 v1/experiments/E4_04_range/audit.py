"""Audit the immutable query stream before reading geometry or scoring hypotheses."""
import argparse
from collections import Counter
from decimal import Decimal
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import (
    LAYERS, SEEDS, TARGETS, WORLDS, audit_norms, check, check_hash, digest, records,
)
from experiments.E4_02_movement.effects import VISUAL_BYTES, read_run
from .protocol import ANCHOR, GRID, SIDES, view
from .scoring import state, summarize


def bf16_nearest(a):
    """Emulate round-to-nearest-even conversion from finite float32 to bfloat16."""
    bits = np.asarray(a, dtype=np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(float)


def check_camera(q):
    side, cm = q['side'], q['cm']
    expected = view(side, cm)[0, :, 0, 3]
    check(q['code'] == [36 if side == 'left' else 27]*4, 'code')
    check(np.array_equal(q['view_x'], bf16_nearest(expected)), ('camera', side, cm))
    return abs(q['view_x'][-1])/.4


def check_adjacent(q, prev):
    if prev is None:
        check(q['adjacent'] is None, 'no previous query')
        return
    check(set(q['adjacent']) == set(TARGETS), 'adjacent layers')
    for k in TARGETS:
        d = q['adjacent'][k]
        a, b, h = d['na'], d['nb'], d['diff']
        check(math.isclose(a, q['delta'][k]['na'], rel_tol=1e-10) and
              math.isclose(b, prev['delta'][k]['na'], rel_tol=1e-10), 'adjacent reference')
        eps = (a+b)*1e-10
        check(0 <= h <= a+b+eps and h+eps >= abs(a-b), 'adjacent triangle')
        check(math.isclose(2*h/(a+b), d['delta'], rel_tol=1e-12), 'adjacent delta')
        if q['hashes'][k] == prev['hashes'][k]:
            check(h == 0, 'equal adjacent hashes')


def verify_pooled(path, expected):
    check(digest(path.read_bytes()) == expected, 'pooled digest')
    with np.load(path, allow_pickle=False) as f:
        check(sorted(f.files) == ['27', '33'], 'pooled keys')
        for k in f.files:
            x = f[k]
            check(x.shape == (4, 2, 2, 2048) and x.dtype == np.float32 and np.isfinite(x).all(),
                  'pooled format')


def audit(gpu, reference, public=False):
    check((gpu/'exit_code').read_text().strip() == '0', 'GPU not successful')
    writes, anchors, _, _ = read_run(reference, crossed=False)
    source = digest((reference/'events.jsonl').read_bytes())
    events = records(gpu/'events.jsonl')
    stream = iter(events)

    def take(stage, **keys):
        row = next(stream, None)
        check(row is not None and row.get('stage', 'module') == stage and
              all(row[k] == v for k, v in keys.items()), (stage, keys))
        if stage in ('query', 'anchor', 'write'):
            check(row['seconds'] > 0, 'time')
        return row

    start = take('start', d01_events=source, seeds=list(SEEDS), grid=list(GRID),
                 layers=list(LAYERS), anchor=ANCHOR)
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    queries, manifest, actual = {}, {}, {}
    for seed in SEEDS:
        for w in WORLDS:
            wr = take('write', seed=seed, world=w, visual_bytes=VISUAL_BYTES)
            check(all(wr[k] == writes[seed, w][k] for k in ('noise', 'hidden', 'kv', 'z')),
                  'historical write mismatch')
            for side in (SIDES if seed % 2 else SIDES[::-1]):
                prev = None
                for cm in (*GRID, ANCHOR):
                    q = take('anchor' if cm == ANCHOR else 'query', seed=seed, world=w,
                             side=side, cm=cm, kv=wr['kv'])
                    actual[str(cm)] = check_camera(q)
                    if cm == ANCHOR:
                        check(q['hashes'] == anchors[seed, w, side]['hashes'], 'anchor mismatch')
                        continue
                    queries[seed, w, side, cm] = q
                    audit_norms(q, queries[seed, 'O', side, cm])
                    check_adjacent(q, prev)
                    prev = q
                    name = f'pooled_{seed}_{w}_{side}_{cm}.npz'
                    check_hash(q['pooled'])
                    if not public:
                        verify_pooled(gpu/name, q['pooled'])
                    manifest[name] = q['pooled']
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'end')
    if not public:
        check({p.name for p in gpu.glob('pooled_*.npz')} == set(manifest), 'file set')
    counts = Counter(e.get('stage', 'module') for e in events)
    times = {k: sum(e['seconds'] for e in events if e.get('stage') == k)
             for k in ('query', 'anchor', 'write')}
    info = dict(counts=counts, seconds=times, gpu=start['gpu'], torch=start['torch'],
                allocated=end['allocated'], reserved=end['reserved'], visual_bytes=VISUAL_BYTES,
                anchor_tensor_matches=counts['anchor']*len(TARGETS),
                events_sha256=digest((gpu/'events.jsonl').read_bytes()), reference_sha256=source,
                pose_endpoint_m=actual, max_grid_rounding_mm=max(
                    abs(actual[str(cm)]-cm/100)*1000 for cm in GRID),
                limitations='Only logged norms and hashes can be checked without raw tensor replay.')
    return queries, manifest, info


def rounding(explicit, actual):
    """Auxiliary BF16 endpoint check only. Physical labels always use commanded distances."""
    changes = []
    for case in explicit:
        if case['world'] == 'O':
            continue
        near = case['meta']['near_x']
        for cm in GRID:
            for r in (16, 20, 24):
                def label(x):
                    return state(Decimal(str(near))-Decimal(str(x))-Decimal(r)/100)
                nominal, rounded = label(cm/100), label(actual[str(cm)])
                if nominal != rounded:
                    changes.append(dict(seed=case['seed'], world=case['world'], cm=cm,
                                        radius_cm=r, nominal=nominal, rounded=rounded))
    return changes


def analyze(gpu, reference, out, public=False):
    out.mkdir(exist_ok=False)
    queries, manifest, info = audit(gpu, reference, public)
    explicit = records(reference/'explicit.jsonl')
    info['explicit_sha256'] = digest((reference/'explicit.jsonl').read_bytes())
    info['rounding_diagnostic'] = rounding(explicit, info['pose_endpoint_m'])
    result, curves, examples = summarize(queries, explicit)
    result['audit'] = info
    (out/'summary.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    (out/'private.sha256').write_text(''.join(f'{h}  {k}\n' for k, h in sorted(manifest.items())))
    for path, data in [('curves.csv', curves), ('contrasts.csv', examples)]:
        with (out/path).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'reference', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--public', action='store_true', help='Skip private pooled arrays for recount only.')
    analyze(**vars(cli.parse_args()))
