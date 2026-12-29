"""D02. Diagnose fresh sensor differences separately from fixed-frame replay."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


FIELDS = ('rgb', 'depth', 'valid', 'K', 'camera_to_world')
KEY = ('seed', 'panel', 'world')


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def emit(handle, record):
    print(json.dumps(record, allow_nan=False), file=handle, flush=True)


def identify(x):
    check(np.isfinite(x).all(), 'nonfinite measurement')
    return dict(dtype=x.dtype.str, shape=list(x.shape), sha256=sha256(x.tobytes()).hexdigest())


def compare_field(fixed, fresh):
    x, y = np.asarray(fixed), np.asarray(fresh)
    left, right = identify(x), identify(y)
    same = x.shape == y.shape
    return dict(fixed=left, fresh=right, exact=left == right,
                changed=int(np.count_nonzero(x != y)) if same else None,
                max_abs=float(np.abs(x.astype(float)-y.astype(float)).max()) if same else None)


def pack(path, frames, pitch):
    arrays = {key: np.stack([f[key] for f in frames]) for key in FIELDS}
    with path.open('xb') as handle:
        np.savez_compressed(handle, pitch=np.asarray(pitch), **arrays)


def unpack(path, expected):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, ('transfer hash', path.name))
    from io import BytesIO
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        check(sorted(archive.files) == sorted((*FIELDS, 'pitch')), 'array names')
        arrays = dict(archive)
    pitch = arrays.pop('pitch')
    check(pitch.shape == (14,) and all(len(x) == 14 for x in arrays.values()), 'frame count')
    return [{k: a[t] for k, a in arrays.items()} for t in range(14)], pitch


def verify(m, frames, pitch, fingerprint):
    check(len(frames) == 14 and list(map(fingerprint, frames)) == m['frames'], 'frame hash')
    check(identify(np.asarray(m['pitch'])) == identify(np.asarray(pitch)), 'pitch mismatch')


def index(path, keys, n):
    rows = list(map(json.loads, path.read_text().splitlines()))
    idx = {tuple(row[k] for k in keys): row for row in rows}
    check(len(rows) == len(idx) == n, path.name)
    return idx


def difference(expected, measured):
    gap = abs(expected['gap'] - measured['gap'])
    check(np.isfinite(gap), 'nonfinite replay gap')
    return dict(gap=measured['gap'], state=measured['state'], tick=measured['tick'],
                pixel=measured['pixel'], abs_diff=gap, state_changed=expected['state'] != measured['state'],
                pixel_changed=expected['pixel'] != measured['pixel'], tick_changed=expected['tick'] != measured['tick'])


def replay(probe, inputs, fixed, actions, out):
    trail, arms = [], []
    with (out/'replay.jsonl').open('x') as handle:
        for m, frames in zip(inputs, fixed):
            key = tuple(m[k] for k in KEY)
            paths = [np.asarray(path, dtype=float) for path in m['paths'].values()]
            tracks, hashes, _ = probe.collect(frames, paths)
            check(hashes == m['frames'], 'input changed')
            for cid, track in zip(m['paths'], tracks):
                ref = actions[(*key, cid)]
                check(len(track) == len(ref['low_trail']) == 14, 'trail')
                per_tick = [difference(old, new) for old, new in zip(ref['low_trail'], track)]
                groups = dict(source=[ref['source_tick']], last=[13], three=[0, 6, 13], all=range(14))
                agg = {k: difference(ref['arms'][k], probe.select(track, ticks))
                       for k, ticks in groups.items()}
                emit(handle, dict(**dict(zip(KEY, key)), cid=cid, low_trail=per_tick, arms=agg))
                trail.extend(per_tick)
                arms.extend(agg.values())

    def summarize(rows):
        return dict(n=len(rows), max_gap_diff=max(r['abs_diff'] for r in rows),
                    **{k: sum(r[k] for r in rows) for k in ('state_changed', 'pixel_changed', 'tick_changed')})

    check(len(trail) == 5376 and len(arms) == 1536, 'replay counts')
    return dict(trail=summarize(trail), arms=summarize(arms))


def run(mode, source, reference, out, box):
    from experiments.E4_05_witness import probe
    for fn in (probe.render, probe.fingerprint, probe.backproject, probe.distances, probe._add_box):
        check(Path(fn.__code__.co_filename).resolve().is_relative_to(out/'frozen_tree'), fn.__name__)
    inputs, cases = probe.audit_inputs(source)
    history = index(reference/'history.jsonl', KEY, 48)
    actions = index(reference/'actions.jsonl', (*KEY, 'cid'), 384)
    check(set(actions) == set(cases), 'case provenance')
    expected_sources = json.loads((reference/'summary.json').read_text())['sources']
    check(all(sha256((source/k).read_bytes()).hexdigest() == v for k, v in expected_sources.items()),
          'source identity')
    names = [f'prefix_{i:02}.npz' for i in range(48)]
    hashes = {}
    if mode == 'compare':
        entries = (box/'frames.sha256').read_text().splitlines()
        for name, line in zip(names, entries):
            h, filename = line.split('  ')
            check(filename == name and not (box/name).is_symlink(), 'manifest order')
            hashes[name] = h
        check(len(entries) == 48 and set(p.name for p in box.glob('*.npz')) == set(names), 'manifest')
    else:
        check(mode == 'export', mode)
    fixed, details = [], []
    with (out/'frames.jsonl').open('x') as log:
        for m, name in zip(inputs, names):
            key = tuple(m[k] for k in KEY)
            check(history[key]['original'] == m['frames'], 'D01 original')
            fresh_meta = deepcopy(m)
            fresh = probe.render(fresh_meta)
            if mode == 'export':
                frames, pitch = fresh, fresh_meta['pitch']
            else:
                frames, pitch = unpack(box/name, hashes[name])
            verify(m, frames, pitch, probe.fingerprint)
            fixed.append(frames)
            for t, frame in enumerate(frames):
                fields = {k: compare_field(frame[k], fresh[t][k]) for k in FIELDS}
                fields['pitch'] = compare_field(m['pitch'][t], fresh_meta['pitch'][t])
                entry = dict(**dict(zip(KEY, key)), tick=t, fields=fields, original=m['frames'][t],
                             fresh=fresh_meta['frames'][t], exact=all(f['exact'] for f in fields.values()))
                emit(log, entry)
                details.append(entry)
    check(len(details) == 672, 'total frames')
    report = dict(mode=mode, fixed_verified=len(details),
                  fresh_original_hash_matches=sum(d['fresh'] == d['original'] for d in details),
                  fresh_exact_including_pitch=sum(d['exact'] for d in details), fields={})
    for k in (*FIELDS, 'pitch'):
        rows = [d['fields'][k] for d in details]
        report['fields'][k] = dict(mismatched_frames=sum(not r['exact'] for r in rows),
                                   changed_elements=sum(r['changed'] for r in rows if r['changed'] is not None),
                                   shape_mismatch=sum(r['changed'] is None for r in rows),
                                   max_abs=max((r['max_abs'] for r in rows if r['max_abs'] is not None), default=None))
    if mode == 'export':
        with (box/'frames.sha256').open('x') as manifest:
            for m, frames, name in zip(inputs, fixed, names):
                path = box/name
                pack(path, frames, m['pitch'])
                h = sha256(path.read_bytes()).hexdigest()
                verify(m, *unpack(path, h), probe.fingerprint)
                print(h, name, sep='  ', file=manifest)
    else:
        report['replay'] = replay(probe, inputs, fixed, actions, out)
    report['transfer_sha256'] = sha256((box/'frames.sha256').read_bytes()).hexdigest()
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if mode == 'compare':
        for k, v in report['replay'].items():
            check(v['state_changed'] == 0 and v['max_gap_diff'] <= 1e-9, ('replay discrepancy', k))
        check(report['replay']['trail']['tick_changed'] == 0, 'reordered frames')


if __name__ == '__main__':
    run(sys.argv[1], *map(Path, sys.argv[2:]))
