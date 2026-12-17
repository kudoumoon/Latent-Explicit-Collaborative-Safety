"""Audit the path replacements using the paired HY event streams."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from experiments.E4_02_history.analyze import (
    LAYERS, SEEDS, SIDES, TARGETS, WORLDS, audit_norms, check, check_hash, digest, records,
)
from experiments.E4_02_movement.effects import VISUAL_BYTES, read_run
from .scoring import summarize


def projection_identity(data):
    for layer in TARGETS:
        a = data['projection'][layer]
        x = data['delta'][layer]['diff']
        y, z = a['donor_diff'], a['to_donor_diff']
        check(min(x, y, z) >= 0, 'invalid norm')
        scale = max(x*x, y*y, z*z)
        check(abs(2*a['dot'] - (x*x + y*y - z*z)) <= 1e-8*scale, 'inner product')
        if y:
            check(math.isclose(a['p'], a['dot']/y**2, rel_tol=1e-12), 'projection sign')
        else:
            check(a['dot'] == 0, 'zero donor')


def audit(gpu, reference):
    check((gpu/'exit_code').read_text().strip() == '0', 'incomplete GPU run')
    writes, anchors, _, _ = read_run(reference, crossed=False)
    source = digest((reference/'events.jsonl').read_bytes())
    events = records(gpu/'events.jsonl')
    stream = iter(events)

    def take(stage, **keys):
        row = next(stream, None)
        check(row is not None and row.get('stage', 'module') == stage and
              all(row[k] == v for k, v in keys.items()), (stage, keys))
        if stage in ('query', 'write'):
            check(row['seconds'] > 0, 'time')
        return row

    start = take('start', d01_events=source, seeds=list(SEEDS), cells=['OO', 'WW', 'WO', 'OW'],
                 layers=list(LAYERS))
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    queries, natural = {}, 0
    seconds = Counter()
    for seed in SEEDS:
        controls = {}
        order = SIDES if seed % 2 else SIDES[::-1]
        mixed = ('WO', 'OW') if seed % 2 else ('OW', 'WO')
        for w in WORLDS:
            wr = take('write', seed=seed, world=w)
            check(all(wr[k] == writes[seed, w][k] for k in ('noise', 'hidden', 'kv', 'z')),
                  'write mismatch')
            seconds['write'] += wr['seconds']
            if w == 'O':
                text = wr['text']
                check_hash(text)
            check(wr['text'] == text, 'text source')
            for cell in (('OO',) if w == 'O' else ('WW', *mixed)):
                src = [writes[seed, 'O' if k == 'O' else w]['kv'] for k in cell]
                for side in order:
                    q = take('query', seed=seed, world=w, cell=cell, side=side, sources=src)
                    seconds[cell] += q['seconds']
                    if w == 'O':
                        controls[side] = q
                    else:
                        queries[seed, w, cell, side] = q
                    audit_norms(q, controls[side])
                    if cell in mixed:
                        projection_identity(q)
                    else:
                        original = anchors[seed, w, side]
                        check(q['projection'] is None and original['hashes'] == q['hashes']
                              and original['delta'] == q['delta'], 'natural replay')
                        natural += 1
        take('verified', seed=seed, text=text)
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'end')
    counts = Counter(e.get('stage', 'module') for e in events)
    check(natural == 72 and counts['query'] == 168, 'query counts')
    info = dict(counts=counts, seconds=seconds, gpu=start['gpu'], torch=start['torch'],
                allocated=end['allocated'], reserved=end['reserved'], visual_bytes=VISUAL_BYTES,
                natural_hashes=natural*len(TARGETS), events_sha256=digest((gpu/'events.jsonl').read_bytes()),
                reference_sha256=source)
    return queries, info


def analyze(gpu, reference, out):
    out.mkdir(exist_ok=False)
    queries, info = audit(gpu, reference)
    result, contrasts, projections = summarize(queries)
    result['audit'] = info
    (out/'summary.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    for path, data in [('contrasts.csv', contrasts), ('projections.csv', projections)]:
        with (out/path).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('gpu', 'reference', 'out'):
        cli.add_argument('--'+key, required=True, type=Path)
    analyze(**vars(cli.parse_args()))
