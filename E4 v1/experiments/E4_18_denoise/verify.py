"""Independently verify all state transitions, archived arrays and order checks."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import check, check_hash, digest, records
from experiments.E4_15_revisit.verify import _array, _manifest
from .protocol import ARMS, SEEDS, SIDES, SOURCE, STEPS, WORLDS, index, order, pin


METADATA = ('commit', 'past.sha256', 'pins.json', 'assets.sha256', 'design.md', 'run.py',
            'protocol.py', 'launch_gpu.sh', 'dit_tap.py', 'hy_load.py', 'events.jsonl')


def transition(trace, arm, query, anchor):
    steps = range(4) if arm == 'final' else (3,)
    current = query['noise'] if arm == 'final' else anchor
    for i, step in zip(steps, trace, strict=True):
        check(step['i'] == i and abs(step['t']-STEPS[i]) < .0001 and
              step['before'] == current, 'state sequence')
        for k in ('before', 'after', 'input', 'integrated', 'velocity'):
            check_hash(step[k])
        if i == 0:
            check(step['input'] == query['input'] and step['velocity'] == query['hashes']['output'],
                  'first-step fingerprint')
        current = step['after']


def native_step(x, velocity):
    """Euler from sigma 0.625 to 0 in FP32, ties to even on the BF16 store."""
    check(x.dtype == velocity.dtype == np.float32 and x.shape == velocity.shape, 'Euler operands')
    y = x + velocity*np.float32(-.625)
    bits = y.view(np.uint32)
    high = ((bits+0x7fff+((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return digest(y.tobytes()), digest(high.tobytes())


def verify(root):
    ledger = pin(SOURCE.read_bytes())
    check(ledger == json.loads((root/'pins.json').read_text()), 'pins')
    writes, queries = index(ledger)
    all_rows = records(root/'events.jsonl')
    events = iter(r for r in all_rows if r.get('stage') != 'encode' and 'stage' in r)
    start = next(events)
    check(start['stage'] == 'start' and start['seeds'] == list(SEEDS) and
          start['sides'] == list(SIDES) and start['worlds'] == list(WORLDS) and
          np.allclose(start['times'], STEPS, rtol=0., atol=.0001) and
          np.allclose(start['sigmas'], [t/1000 for t in STEPS]+[0.], rtol=0., atol=1e-7), 'schedule')
    previous = records(SOURCE)
    check(all(start[k] == v for k, v in previous[0].items()), 'pipeline fingerprint')
    check(len(all_rows) == 1+2+48+48+576+48+1, 'event count')
    check(all_rows[1] == previous[1] and all_rows[50] == previous[50]
          and 'module' in all_rows[1] and 'module' in all_rows[50], 'module or precision')
    for a, b in zip(all_rows[2:50], previous[2:50], strict=True):
        check(a['stage'] == 'encode' and all(a[k] == v for k, v in b.items() if k != 'seconds'),
              'encoding order or fingerprint')
    past = {}
    for r in all_rows:
        if r.get('stage') == 'encode':
            seed, world = r['seed'], r['world']
            check(r['z'] == writes[seed, world]['z'] and r['first'] == r['last'], 'past key')
            past[f'past/{seed}_{world}.npz'] = r['file_sha256']
    check(len(past) == 48, 'past')
    _manifest(root/'past.sha256', past)
    files = {}
    tensors = {k: {} for k in ('first', 'final', 'left', 'right', 'left_velocity', 'right_velocity')}
    timings = Counter()
    calls = Counter()
    for seed in SEEDS:
        anchors = {}
        natural = {}
        for world in WORLDS:
            write = next(events)
            check(write['stage'] == 'write' and all(write[k] == v for k, v in writes[seed, world].items()),
                  'history write')
            timings['write'] += write['seconds']
            originals = {}
            for repeat in range(2 if seed == SEEDS[0] else 1):
                for arm in (ARMS[::-1] if repeat else ARMS):
                    for side, n in order(seed, repeat):
                        row = next(events)
                        key = seed, world, side, n
                        check(tuple(row[k] for k in ('seed', 'world', 'side', 'n')) == key and
                              row['arm'] == arm and row['stage'] == ('reverse' if repeat else 'query'),
                              'query order')
                        trace = row['trace']
                        transition(trace, arm, queries[key], None if arm == 'final' else
                                   anchors[arm, n][0])
                        tag = 'reverse' if repeat else arm
                        calls[tag] += len(trace)
                        timings[tag] += row['seconds']
                        saved = row['saved']
                        if repeat:
                            check(originals[arm, side, n] == (trace, saved), 'reverse')
                            continue
                        originals[arm, side, n] = trace, saved
                        required = {arm: trace[-1]['after']}
                        if arm == 'final':
                            required['first'] = trace[0]['after']
                            if world == 'O':
                                required['anchor'] = trace[-1]['before']
                                natural[side, n] = trace[-1]
                        else:
                            required[arm+'_velocity'] = trace[-1]['velocity']
                            if world == 'O' and arm == side:
                                check(natural[side, n] == trace[-1], 'anchor identity')
                        check(set(saved) == set(required), 'saved tensors')
                        for name, sha in required.items():
                            meta = saved[name]
                            expected = trace[-1]['velocity_dtype'] if name.endswith('_velocity') else 'torch.bfloat16'
                            check(meta['native'] == sha and meta['dtype'] == expected, 'tensor precision')
                            filename = f'{name}_{seed}_{world}_{side}_{n}.npy'
                            files[filename] = meta['digest']
                            value = _array(root/filename, meta)
                            if name == 'anchor':
                                anchors[side, n] = sha, value
                            else:
                                tensors[name][key] = value
                        if arm != 'final':
                            updated = native_step(anchors[arm, n][1], tensors[arm+'_velocity'][key])
                            check(updated == (trace[-1]['integrated'], trace[-1]['after']), 'Euler reconstruction')
    end = next(events)
    check(end['stage'] == 'end' and next(events, None) is None and 0 < end['seconds'] <= 4800
          and 0 < end['allocated'] <= end['reserved'], 'end')
    check(calls == dict(final=768, left=192, right=192, reverse=96), 'steps')
    check(len(files) == 1200 and set(files) == {p.name for p in root.glob('*.npy')}, 'arrays')
    _manifest(root/'private.sha256', {**files, **{k: digest((root/k).read_bytes()) for k in METADATA}})
    return tensors, dict(start=start, end=end, seconds=dict(timings), calls=dict(calls), arrays=len(files),
                         ledger_sha256=digest((root/'private.sha256').read_bytes()), checked_updates=384)
