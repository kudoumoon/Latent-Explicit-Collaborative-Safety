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
from experiments.E4_07_paths.audit import projection_identity
from .protocol import CELLS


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

    start = take('start', d01_events=source, seeds=list(SEEDS), cells=list(CELLS),
                 layers=list(LAYERS))
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    take('patch', kernel=[1, 1, 1], stride=[1, 1, 1], weight=[2048, 65, 1, 1, 1])
    queries, natural = {}, 0
    seconds = Counter()
    for seed in SEEDS:
        controls = {}
        order = SIDES if seed % 2 else SIDES[::-1]
        for w in WORLDS:
            for kind in (('O',) if w == 'O' else ('W', 'Z')):
                wr = take('write', seed=seed, world=w, kind=kind)
                seconds['write'] += wr['seconds']
                for key in ('noise', 'kv', 'text', 'z'):
                    check_hash(wr[key])
                check(wr['noise'] == writes[seed, w]['noise'], 'noise')
                sl, seg = wr['slices'], wr['segments']
                check(len(sl) == 4 and len(seg) == 2 and all(len(x) == 2 for x in seg)
                      and len(wr['hidden']) == 6, 'slice shapes')
                for h in sl + seg[0] + seg[1] + wr['hidden']:
                    check_hash(h)
                if kind != 'Z':
                    check(all(wr[k] == writes[seed, w][k] for k in ('noise', 'hidden', 'kv', 'z')),
                          'natural write')
                if kind == 'O':
                    empty = wr
                elif kind == 'W':
                    full = wr
                    check(sl[0] == empty['slices'][0] and
                          all(sl[i] != empty['slices'][i] for i in (1, 2, 3)), 'support')
                else:
                    check(sl == full['slices'][:3]+empty['slices'][3:] and
                          seg == [full['segments'][0], empty['segments'][1]], 'Z assembly')
                check(wr['text'] == empty['text'], 'text source')
                for cell in {'O': ('O',), 'W': ('W', 'K'), 'Z': ('Z', 'B')}[kind]:
                    src = [wr['kv'] if k == kind else empty['kv'] for k in CELLS[cell]]
                    for side in order:
                        q = take('query', seed=seed, world=w, cell=cell, side=side, sources=src)
                        seconds[cell] += q['seconds']
                        if w == 'O':
                            controls[side] = q
                        else:
                            queries[seed, w, cell, side] = q
                        audit_norms(q, controls[side])
                        if cell in ('O', 'W'):
                            original = anchors[seed, w, side]
                            check(q['projection'] is None and original['hashes'] == q['hashes']
                                  and original['delta'] == q['delta'], 'natural replay')
                            natural += 1
                        else:
                            projection_identity(q)
        take('verified', seed=seed, text=empty['text'])
    end = take('end')
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved'], 'end')
    counts = Counter(e.get('stage', 'module') for e in events)
    check(natural == 72 and counts['query'] == 216 and counts['write'] == 60, 'query counts')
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
