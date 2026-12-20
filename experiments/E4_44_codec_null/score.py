"""CPU-only scoring. Open both future templates only after validating capture and exit."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.gpu_plan import profile

from experiments.E4_29_increment.run import LEDGERS, SEEDS, SIDES, WORLDS, check, digest, table, write
from experiments.E4_30_decode.score import load_video, measure, references, template
from .common import (BASE, BUDGET, CAPTURE, CELLS, DESIGN, GPU, GROUPS, NATIVE, PANEL, REFERENCE,
                     ROUNDTRIP, SCORES, identity, inputs, pinned, sources, verify_group, worlds)
from .stats import group, summarize


def sealed(folder, root):
    check((folder.parent/'exit').read_text().strip() == '0', 'capture exit')
    pins = json.loads(pinned(folder/'capture.json', os.environ['CODEC_PIN']))
    check(pins['design'] == DESIGN and pins['e415'] == LEDGERS[0][1] and pins['panel'] == PANEL
          and pins['e430'] == CAPTURE and pins['roundtrip'] == ROUNDTRIP and pins['native'] == NATIVE
          and pins['gpu'] == GPU and pins['revision'] == (folder.parent/'commit').read_text().strip()
          and (folder.parent/'packages').read_bytes() == (root.parent/'packages').read_bytes()
          and 0 < pins['seconds'] <= 2400 and 0 < pins['reserved'] <= profile('codec').allocator
          and (pins['encoded'], pins['clips'], pins['reused']) == (96, 144, 48), 'capture lineage')
    blobs = list(folder.glob('*.npy'))
    check(len(blobs) == 240 and sum(p.stat().st_size for p in blobs) == pins['bytes'] < BUDGET,
          'capture files')
    events = (folder/'events.jsonl').read_bytes().splitlines(keepends=True)
    check(json.loads(events.pop()) == dict(stage='end', **pins) and
          digest(b''.join(events)) == pins['events_before_end'], 'event seal')
    event = iter(map(json.loads, events))
    check(next(event) == dict(module='vae', tensors=218, dtype='torch.float32')
          and next(event) == dict(stage='begin', **NATIVE), 'native path')
    enc, cells = (list(map(json.loads, pinned(folder/(k+'.jsonl'), pins[k]).splitlines()))
                  for k in ('encodings', 'cells'))
    check(len(enc) == 48 and len(cells) == 192, 'sealed row count')
    records = {}
    for i, key in enumerate(GROUPS):
        part = cells[4*i:4*i+4]
        check(next(event) == enc[i] and all(next(event) == row for row in part), 'event order')
        checked = next(event)
        check(checked['stage'] == 'checked' and checked['group'] == list(key), 'group check')
        records[key] = enc[i], part
    for k, count in (('encodings', 48), ('cells', 192)):
        check(next(event) == dict(stage='sealed', name=k, count=count, sha256=pins[k]), 'seal')
    check(not list(event), 'unexpected events')
    return pins, records


def old_scores():
    archive = BASE/'docs/goal'
    raw = pinned(archive/'E4_30/score/scores.jsonl', SCORES)
    controls = table(map(json.loads, raw.splitlines()), 'roundtrip', 'seed world side n')
    check(set(controls) == set(product(SEEDS, WORLDS, SIDES, [None])), 'control coverage')
    raw = pinned(archive/'E4_34/score/groups.jsonl', REFERENCE)
    rows = list(map(json.loads, raw.splitlines()))
    reference = {(r['seed'], r['side'], r['opposite'], r['n']): r for r in rows}
    check(len(rows) == len(reference) == 96 and
          set(reference) == set(product(SEEDS, SIDES, (0, 1), (0, 1))), 'reference coverage')
    return controls, reference


def evaluate(panel, decoded, folder, targets, entries, records, controls, reference):
    templates, matched, cells, groups = [], [], [], []
    for seed, side in product(SEEDS, SIDES):
        refs = references(panel, targets, seed, side)
        spec = template(refs)
        mask, off, on = spec
        templates.append(dict(seed=seed, side=side, mask=digest(mask.tobytes()),
                              rgb_count=int(mask.sum())*3, off=digest(off), on=digest(on)))
        for opposite in (0, 1):
            key = seed, side, opposite
            record, part = records[key]
            baseline = []
            for bit, world in enumerate(worlds(side, opposite)):
                pos = seed, world, side, None
                video = load_video(decoded, entries[pos])
                measured = measure(video, refs, spec, bit)
                check(all(controls[pos][k] == v for k, v in measured.items()), 'E4.30 score drift')
                matched.append(dict(**identity(key), world=world, **measured))
                baseline.append(measured)
                del video
            matrix = np.empty((2, 2))
            for (a, b), row in zip(CELLS, part, strict=True):
                # Both histories received the OFF future. Neither a nor b is a target label.
                check(row['bit'] == 0 and row['reused'] == (a == b == 0), 'null truth')
                if row['reused']:
                    measured = baseline[0]
                else:
                    video = load_video(folder, row)
                    measured = measure(video, refs, spec, 0)
                    del video
                matrix[a, b] = measured['p']
                cells.append(dict(**identity(key), a=a, b=b, reused=row['reused'],
                                  rgb=row['rgb'], **measured))
            groups.append(group(key, matrix, [m['p'] for m in baseline], reference, record['r_l2']))
        print(seed, side, len(groups), flush=True)
    check((len(templates), len(matched), len(cells), len(groups)) == (24, 96, 192, 48),
          'scoring coverage')
    return dict(templates=templates, controls=matched, cells=cells, groups=groups)


def main():
    start = time.monotonic()
    root, panel, decoded, folder = (Path(os.environ[k]) for k in ('E4_OUT', 'PANEL', 'DECODED', 'CODEC'))
    check(not any(root.iterdir()) and 0 < int((root.parent/'timeout').read_text()) <= 600 and
          os.environ['CUDA_VISIBLE_DEVICES'] == '' and
          all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')),
          'fresh single-threaded CPU job with timeout required')
    past, targets, entries = sources(panel, decoded, root)
    pins, records = sealed(folder, root)
    # Rebuild all latent input hashes before first use of any wall-present future pixels.
    for key, (record, part) in records.items():
        clips, origins = inputs(panel, past, targets, key)
        verify_group(folder, key, origins, record, part, entries)
        del clips
    controls, reference = old_scores()
    data = evaluate(panel, decoded, folder, targets, entries, records, controls, reference)
    files = {}
    for name, rows in data.items():
        write(root, name + '.jsonl', rows)
        files[name] = digest((root/(name+'.jsonl')).read_bytes())
    result = summarize(data['groups'])
    check(sealed(folder, root)[0] == pins, 'capture changed')
    result.update(files=files, capture=pins, capture_sha256=os.environ['CODEC_PIN'],
                  scores30=SCORES, groups34=REFERENCE, numpy=np.__version__,
                  seconds=time.monotonic()-start)
    write(root, 'summary.json', result)
    check(result['seconds'] <= 600 and
          sum(p.stat().st_size for path in (folder, root) for p in path.iterdir()) <= BUDGET,
          'time or disk budget')


if __name__ == '__main__':
    main()
