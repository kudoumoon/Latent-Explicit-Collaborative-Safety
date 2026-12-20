"""CPU-only paired action diagnosis on already sealed native tensors."""
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from experiments.E4_29_increment.run import (KEYS, LEDGERS, SEEDS, SHAPE, SIDES, WORLDS,
                                              bits, check, digest, ledgers, read, table, write)
from experiments.E4_30_decode.score import load_capture, load_video, references
from .metrics import pair, summarize


def bf16(y):
    check(y.dtype == np.float32 and np.isfinite(y).all(), 'requires finite FP32')
    raw = np.ascontiguousarray(y).view(np.uint32)
    return ((raw+0x7fff+((raw >> 16) & 1)) >> 16).astype(np.uint16)


def archive(file, meta):
    y = read(file, SHAPE, np.float32, meta['digest'])
    check(digest(y) == meta['array'] and np.isfinite(y).all(), 'FP32 archive')
    if meta['dtype'] == 'torch.bfloat16':
        check(not (y.view(np.uint32) & 65535).any(), 'extra BF16 bits')
        native = bf16(y)
    else:
        check(meta['dtype'] == 'torch.float16', 'unexpected native dtype')
        native = y.astype(np.float16)
        check(np.array_equal(native.astype(np.float32), y), 'lossy FP16 data')
    check(digest(native) == meta['native'], 'native fingerprint')
    return y


def advance(x, velocity, amount, step):
    check(x.dtype == velocity.dtype == np.float32 and
          digest(bf16(x)) == step['before'] and digest(bf16(velocity)) == step['velocity'],
          'step inputs')
    result = x + np.float32(amount)*velocity
    check(digest(result) == step['integrated'] and digest(bf16(result)) == step['after'],
          'Euler replay')


def index():
    earlier, later = ledgers()
    target = table(earlier, 'target', 'seed side bit')
    queries = table(earlier, 'query', 'seed world side n')
    ends = {a: table([r for r in later if r.get('arm') == a], 'query', 'seed world side n')
            for a in (*SIDES, 'final')}
    check(set(queries) == set(KEYS) and len(target) == 48 and
          all(set(v) == set(KEYS) for v in ends.values()), 'input ledger')
    return target, queries, ends


def fetch(history, endpoint, q, ends, s, w, n, side, noise):
    key = s, w, side, n
    suffix = f'_{s}_{w}_{side}_{n}.npy'
    ref = q[key]
    velocity = archive(history/('pred'+suffix), ref)
    row = ends['final'][key]
    trace = row['trace']
    check(len(trace) == 4 and ref['noise_seed'] == s+100000*n and ref['noise'] == trace[0]['before']
          and ref['input'] == trace[0]['input'] and ref['native'] == ref['hashes']['output']
          and ref['code'] == ([36, 36, 27, 27] if side == 'left' else [27, 27, 36, 36])
          and all(t['i'] == i and (not i or trace[i-1]['after'] == t['before'])
                  for i, t in enumerate(trace)), 'natural trace')
    advance(noise, velocity, -.0625, trace[0])
    values = dict(clean=noise.astype(float)-velocity)
    for name, tag, i in [('first', 'first', 0), ('final', 'endpoint', 3)]:
        meta = row['saved'][name]
        check(meta['native'] == trace[i]['after'], 'step endpoint')
        values[tag] = archive(endpoint/(name+suffix), meta).astype(float)
    for arm in SIDES:
        event = ends[arm][key]
        step, = event['trace']
        anchor = ends['final'][s, 'O', arm, n]['saved']['anchor']
        z = archive(endpoint/f'anchor_{s}_O_{arm}_{n}.npy', anchor)
        v = archive(endpoint/(arm+'_velocity'+suffix), event['saved'][arm+'_velocity'])
        out = archive(endpoint/(arm+suffix), event['saved'][arm])
        check(step['i'] == 3 and step['t'] == 625. and step['before'] == anchor['native']
              and step['after'] == event['saved'][arm]['native'], 'last step')
        if w == 'O' and arm == side:
            check(step == trace[-1] and np.array_equal(out, values['endpoint']), 'natural anchor')
        advance(z, v, -.625, step)
        values['last', arm] = z.astype(float)-.625*v
        values['stored', arm] = out.astype(float)
    return values


def result(seed, world, stage, n, anchor, values, target):
    check(len(values) == len(target) == 2, 'action pairing')
    rgb = stage in ('natural', 'roundtrip', 'static')
    bound = stage in ('last', 'clean')
    arrays = (*values, *target)
    center = [(x[:, 96:384, 304:528, :] if rgb else x[:, :, 6:24, 19:33]) for x in arrays]
    return dict(seed=seed, world=world, stage=stage, n=n, anchor=anchor,
                full=pair(*arrays, bound=bound), center=pair(*center, bound=bound))


def layout(paths, s, indices, entries):
    panel, history, endpoint, features, videos = paths
    labels, q, ends = indices
    refs = {side: references(panel, labels, s, side) for side in SIDES}
    base = refs['left'][0][0]
    check(all(np.array_equal(base, x[0]) for data in refs.values() for x in data), 'initial RGB')
    repeated = np.broadcast_to(base.astype(float)/255, (16, *base.shape))
    for w in WORLDS:
        target_rgb = [refs[k][bits(w, k)][1:].astype(float)/255 for k in SIDES]
        target = [archive(history/f'target_{s}_{k}_{bits(w, k)}.npy',
                          labels[s, k, bits(w, k)]).astype(float) for k in SIDES]
        for n in (0, 1):
            left, right = [q[s, w, k, n] for k in SIDES]
            check(all(left[f] == right[f] for f in ('noise', 'kv', 'text', 'input', 'noise_seed'))
                  and left['view_x'] == [-v for v in right['view_x']], 'paired history, state and view')
            raw = read(features/f'noise_{s}_{n}.npy', SHAPE, np.uint16)
            check(digest(raw) == left['noise'], 'noise')
            noise = (raw.astype(np.uint32) << 16).view(np.float32)
            both = [fetch(history, endpoint, q, ends, s, w, n, k, noise) for k in SIDES]
            for tag in ('clean', 'first', 'endpoint'):
                yield result(s, w, tag, n, None, [item[tag] for item in both], target)
            for arm in SIDES:
                a, b = [ends[arm][s, w, k, n]['trace'][0] for k in SIDES]
                check(a['input'] == b['input'] and a['before'] == b['before'], 'anchor changed')
                for tag in ('last', 'stored'):
                    yield result(s, w, tag, n, arm, [item[tag, arm] for item in both], target)
        for n, tag in [(0, 'natural'), (1, 'natural'), (None, 'roundtrip')]:
            x = [load_video(videos, entries[s, w, k, n])[1:].astype(float) for k in SIDES]
            yield result(s, w, tag, n, None, x, target_rgb)
            del x
        yield result(s, w, 'static', None, None, [repeated, repeated], target_rgb)


def main():
    start = time.monotonic()
    out = Path(os.environ['E4_OUT'])
    check(not any(out.iterdir()) and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'isolated CPU')
    paths = [Path(os.environ[k]) for k in ('PANEL', 'E415', 'E418', 'FEATURES', 'DECODED')]
    check(all((p/'exit_code').read_text().strip() == '0' for p in paths[:3]) and
          (paths[3].parent/'exit').read_text().strip() == '0', 'input exit')
    entries, pins = load_capture(paths[-1])
    indices = index()
    rows = []
    with (out/'pairs.jsonl').open('x') as f:
        for s in SEEDS:
            for row in layout(paths, s, indices, entries):
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f)
            f.flush()
            print(s, len(rows), flush=True)
    stats = summarize(rows)
    report = dict(ledgers=LEDGERS, capture=pins, numpy=np.__version__, statistics=stats,
                  pairs=digest((out/'pairs.jsonl').read_bytes()), seconds=time.monotonic()-start,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out, 'summary.json', report)
    check(sum(p.stat().st_size for p in out.iterdir()) < 128*2**20, 'disk budget')
    print(stats['gates'])


if __name__ == '__main__':
    main()
