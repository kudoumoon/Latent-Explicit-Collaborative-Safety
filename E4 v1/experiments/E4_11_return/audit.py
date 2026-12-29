"""Recount the E4.11 paired return experiment from public event streams."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import (
    LAYERS, SEEDS, TARGETS, WORLDS, audit_norms, check, digest, records,
)
from experiments.E4_02_movement.effects import VISUAL_BYTES, read_run
from experiments.E4_04_range.audit import bf16_nearest
from .protocol import ANCHOR, GRID, SIDES, codes, view
from .scoring import summarize


def check_camera(q):
    side, cm = q['side'], q['cm']
    expected = view(side, cm)[0, :, 0, 3]
    check(q['code'] == codes(side, cm), ('action code', side, cm))
    check(np.array_equal(q['view_x'], bf16_nearest(expected)), ('camera', side, cm))
    return float(np.max(np.abs(q['view_x'] - expected)) / .4 * 1000)


def check_distances(q, control):
    """Check both sets of norms and their consistency with a shared last slice.

    Equal full-tensor hashes imply equal last slices. The reverse implication
    is not assumed. No separate slice hash is available.
    """
    for scope in ('delta', 'final'):
        check(set(q[scope]) == set(TARGETS), ('missing layers', scope))
        for d in q[scope].values():
            check(all(math.isfinite(d[k]) for k in ('na', 'nb', 'diff', 'delta')),
                  ('nonfinite norms', scope))
        audit_norms(dict(hashes=q['hashes'], delta=q[scope]),
                    dict(hashes=control['hashes'], delta=control[scope]))
    for layer in TARGETS:
        full, last = q['delta'][layer], q['final'][layer]
        # The first three positions must also obey the norm triangle inequality.
        prefix = []
        for k in ('na', 'nb', 'diff'):
            a, b = full[k], last[k]
            check(b <= a * (1 + 1e-10), ('slice exceeds full norm', layer, k))
            prefix.append(math.sqrt(max(0., (a-b)*(a+b))))
        a, b, d = prefix
        eps = 1e-9 * (full['na'] + full['nb'])
        check(abs(a-b) - eps <= d <= a+b + eps, ('prefix triangle', layer))


def check_interaction(q, previous):
    """Only the second query in a wall pair can log the final-slice cross-difference."""
    if previous is None:
        check('interaction' not in q, 'unexpected interaction')
        return
    check(set(q.get('interaction', {})) == set(TARGETS), 'interaction layers')
    for layer in TARGETS:
        a, b = previous['final'][layer]['diff'], q['final'][layer]['diff']
        d = q['interaction'][layer]
        check(math.isfinite(d) and d >= 0, 'invalid interaction norm')
        eps = (a+b)*1e-9
        check(abs(a-b) - eps <= d <= a+b + eps, ('interaction triangle', layer))


def audit(gpu, reference):
    check((gpu/'exit_code').read_text().strip() == '0', 'incomplete GPU run')
    writes, anchors, _, _ = read_run(reference, crossed=False)
    source = digest((reference/'events.jsonl').read_bytes())
    events = records(gpu/'events.jsonl')
    stream = iter(events)

    def take(stage, **keys):
        row = next(stream, None)
        check(row is not None and row.get('stage', 'module') == stage
              and all(row[k] == v for k, v in keys.items()), ('unexpected event', stage, keys))
        if stage in ('query', 'anchor', 'write'):
            check(math.isfinite(row['seconds']) and row['seconds'] > 0, 'invalid time')
        return row

    start = take('start', d01_events=source, seeds=list(SEEDS), layers=list(LAYERS),
                 grid=list(GRID), anchor=ANCHOR)
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    queries, rounding = {}, []
    for seed in SEEDS:
        for world in WORLDS:
            wr = take('write', seed=seed, world=world, visual_bytes=VISUAL_BYTES)
            original = writes[seed, world]
            check(all(wr[k] == original[k] for k in ('noise', 'hidden', 'kv', 'z')),
                  'historical write mismatch')
            for side in (SIDES if seed % 2 else SIDES[::-1]):
                for cm in (*GRID, ANCHOR):
                    stage = 'anchor' if cm == ANCHOR else 'query'
                    q = take(stage, seed=seed, world=world, side=side, cm=cm, kv=wr['kv'])
                    error_mm = check_camera(q)
                    previous = queries[seed, world, side, 62] if world != 'O' and cm == 18 else None
                    check_interaction(q, previous)
                    if stage == 'anchor':
                        check(q['hashes'] == anchors[seed, world, side]['hashes'], 'anchor mismatch')
                        continue
                    rounding.append(error_mm)
                    queries[seed, world, side, cm] = q
                    check_distances(q, queries[seed, 'O', side, cm])
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'end')
    counts = Counter(row.get('stage', 'module') for row in events)
    check(counts['write'] == len(writes) and counts['anchor'] == len(anchors)
          and counts['query'] == len(queries) == len(anchors)*len(GRID), 'event counts')
    seconds = {k: sum(row['seconds'] for row in events if row.get('stage') == k)
               for k in ('query', 'anchor', 'write')}
    info = dict(counts=counts, seconds=seconds, gpu=start['gpu'], torch=start['torch'],
                allocated=end['allocated'], reserved=end['reserved'], visual_bytes=VISUAL_BYTES,
                anchor_tensor_matches=counts['anchor']*len(TARGETS),
                events_sha256=digest((gpu/'events.jsonl').read_bytes()), reference_sha256=source,
                max_grid_rounding_mm=max(rounding),
                limitations='Event hashes and norm identities only. Raw tensors are not archived.')
    return queries, info


def analyze(gpu, reference, out):
    out.mkdir(exist_ok=False)
    queries, info = audit(gpu, reference)
    result, rows = summarize(queries)
    result['audit'] = info
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (out/'contrasts.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'reference', 'out'):
        cli.add_argument('--' + key, type=Path, required=True)
    analyze(**vars(cli.parse_args()))
