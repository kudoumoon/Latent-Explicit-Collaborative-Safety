"""Post hoc paired replay. All output files must be new, archive is read-only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from attribution import D, ROOT, ROW, WIDTH, diagnose, replay, summarize
from field import Door, state

PIN = 'c5f259d3d2db2adbf793a074c76aa16bd6ad23367638e6a9aaa5e5d923d95db1'
CONTROLS = ('opposite_turn', 'mirror', 'zero_y', 'reverse_pixels', 'mirror_reverse_pixels')


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'archive or dependency mismatch: {path}')
    return path


def table(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Archive:
    def __init__(self, root):
        self.root = root
        self.hashes = json.loads(checked(root / 'snapshot_manifest.json', PIN).read_text())['files']
        for name, digest in self.hashes.items():
            if name.startswith('code/') and name.endswith(('.py', '.json')) and not name.startswith('code/tests/'):
                checked(ROOT / name[5:], digest)
        self.runs = {r['episode']: r for r in self.read('execution.csv')
                     if r['episode'].endswith('_PENETRATION')}
        assert set(self.runs) == {f'{s}_{t}_PENETRATION' for s in range(206201, 206301)
                                  for t in ('early', 'late')}
        self.answers = {(r['episode'], int(r['angle']), r['policy']): r
                        for r in self.read('results.csv') if r['episode'] in self.runs
                        and abs(int(r['angle'])) == int(self.runs[r['episode']]['target'])
                        and r['policy'] in ('last', 'spread')}
        assert len(self.answers) == 800

    def verify(self, name):
        return checked(self.root / name, self.hashes[name])

    def read(self, name):
        with self.verify(name).open() as f:
            yield from csv.DictReader(f)

    def episode(self, name):
        prefix = f'raw/{name}/'
        trace = json.loads(self.verify(prefix + 'trace.json').read_text())
        with np.load(self.verify(prefix + 'frames.npz')) as data:
            arrays = {k: data[k] for k in ('valid', 'depth', 'K', 'eye', 'camera_to_world', 'rgb')}
        assert all(len(a) == 16 for a in arrays.values()) and len(trace['poses']) == 16
        with np.load(self.verify(prefix + 'labels.npz')) as data:
            gaps = data['gaps'].min(axis=1)
        frames = [{k: a[t] for k, a in arrays.items()} for t in range(16)]
        return frames, trace, dict(zip(D, gaps.tolist(), strict=True))

    def check_result(self, name, angle, ref, row):
        for rule, prefix in [('last', 'last_'), ('spread', '')]:
            archived = self.answers[name, angle, rule]
            assert float(archived['reference']) == ref and archived['truth'] == state(ref) == 'PENETRATION'
            assert archived['t'] == '15' and archived['timing'] == name.split('_')[1]
            for key in ('gap', 'source', 'observed', 'missing', 'decision'):
                actual = row[prefix + key]
                assert str(actual if actual is not None else '') == archived[key], (name, angle, rule, key)


def control_poses(poses, mode):
    if mode not in ('opposite_turn', 'mirror', 'zero_y'):
        raise ValueError(mode)
    return [(x, -y if mode == 'mirror' else 0. if mode == 'zero_y' else y,
             yaw if mode == 'zero_y' else -yaw) for x, y, yaw in poses]


def render(room, poses, mode):
    return [{k: np.asarray(v) for k, v in room.sample(p).items()} for p in control_poses(poses, mode)]


def mirror_error(original, mirrored):
    # After R2's correction cx=48, 96-u is the reflected column, not 95-u.
    def rows(frames, k):
        return np.stack([f[k][ROW, 1:] for f in frames])
    a, b = rows(original, 'valid'), rows(mirrored, 'valid')[:, ::-1]
    diff = np.abs(rows(original, 'depth') - rows(mirrored, 'depth')[:, ::-1])[a & b]
    return dict(paired=int(diff.size), validity_flips=int(np.sum(a ^ b)),
                unpaired_per_view=len(original), over_mm=int(np.sum(diff > .001)),
                max_m=float(diff.max()) if diff.size else None)


def record(name, angle, sign, ref, playback, trace, mode, gpu=None):
    row, series = diagnose(playback, angle, gpu)
    result = dict(episode=name, timing=name.split('_')[1], mode=mode, angle=angle, sign=sign,
                  side='same' if angle * sign > 0 else 'opposite', reference=ref, **row)
    print(json.dumps(dict(episode=name, mode=mode, angle=angle, series=series, result=result),
                     allow_nan=False, separators=(',', ':')), file=trace)
    return result


def paired_controls(run, frames, poses, gaps, baseline, trace, projection):
    name = run['episode']
    room = Door(float(run['x']), float(run['half_width']))
    try:
        mirror = render(room, poses, 'mirror')
        projection[name] = mirror_error(frames, mirror)
        for mode in CONTROLS:
            reflected = mode.startswith('mirror')
            view = mirror if reflected else frames if mode == 'reverse_pixels' else render(room, poses, mode)
            play = replay(view, reverse=mode.endswith('pixels'))
            for original in baseline:
                angle = original['angle'] * (-1 if reflected else 1)
                sign = original['sign'] * (-1 if reflected or mode == 'opposite_turn' else 1)
                row = record(name, angle, sign, gaps[angle], play, trace, mode)
                row.update(base_angle=original['angle'], base_gap=original['gap'],
                           base_decision=original['decision'], base_raw_gap=original['raw_gap'],
                           base_raw_hit=original['raw_hit'], base_dedup_hit=original['dedup_hit'])
                yield row
    finally:
        room.close()


def contrasts(rows):
    pairs = dict(raw_flips=sum(r['base_raw_hit'] != r['raw_hit'] for r in rows),
                 dedup_flips=sum(r['base_dedup_hit'] != r['dedup_hit'] for r in rows),
                 decision_flips=sum(r['decision'] != r['base_decision'] for r in rows),
                 new_pass=sum(r['decision'] == 'PASS' and r['base_decision'] != 'PASS' for r in rows),
                 lost_pass=sum(r['decision'] != 'PASS' and r['base_decision'] == 'PASS' for r in rows),
                 raw_max_abs_m=max(abs(r['raw_gap'] - r['base_raw_gap']) for r in rows),
                 final_max_abs_m=max(abs(r['gap'] - r['base_gap']) for r in rows))
    return dict(paired=pairs, **summarize(rows))


def main(root, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    if not out.is_dir() or out.resolve().is_relative_to(root.resolve()):
        raise ValueError('supply an existing output directory outside the read-only archive')
    archive = Archive(root)
    results, controls, projection, gpu = [], [], {}, []
    with (out / 'trace.jsonl').open('x') as trace:
        for n, (name, run) in enumerate(archive.runs.items(), 1):
            frames, source, gaps = archive.episode(name)
            original = replay(frames)
            events = [e for e in source['updates'] if e['rule'] == 'spread']
            for actual, saved in zip(original[2], events, strict=True):
                assert actual == {k: saved[k] for k in actual}, (name, actual['t'])
            baseline = []
            for angle in (-int(run['target']), int(run['target'])):
                row = record(name, angle, int(run['sign']), gaps[angle], original, trace, 'original', gpu)
                archive.check_result(name, angle, gaps[angle], row)
                baseline.append(row)
            results.extend(baseline)
            if baseline[0]['timing'] == 'early':
                controls.extend(paired_controls(run, frames, source['poses'], gaps, baseline, trace, projection))
            if n % 20 == 0:
                print(f'{n}/200 histories verified', flush=True)
    assert len(results) == len(gpu) == 400 and len(projection) == 100
    assert len(controls) == 200 * len(CONTROLS)
    assert len({(r['episode'], r['mode'], r['angle']) for r in results + controls}) == 1400
    points, segment, gap = (np.concatenate(col) for col in zip(*gpu))
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in (points, segment, gap))
    assert points.shape == segment.shape == (len(gap), 3) and len(gap) == sum(r['raw_n'] for r in results)
    with (out / 'raw.npz').open('xb') as f:
        np.savez(f, points=points, segment=segment, gap=gap)
    table(out / 'results.csv', results)
    table(out / 'comparison.csv', controls)
    table(out / 'mirror.csv', [dict(episode=k, **v) for k, v in projection.items()])
    summary = dict(snapshot=PIN, frames_verified=16 * len(archive.runs), gpu_rows=len(gap),
                   original=summarize(results), **{t: summarize([r for r in results if r['timing'] == t])
                                                   for t in ('early', 'late')},
                   controls={m: contrasts([r for r in controls if r['mode'] == m]) for m in CONTROLS},
                   mirror_depth={k: sum(r[k] for r in projection.values())
                                 for k in ('paired', 'validity_flips', 'over_mm', 'unpaired_per_view')})
    summary['mirror_depth']['max_m'] = max(r['max_m'] for r in projection.values())
    with (out / 'metrics.json').open('x') as f:
        json.dump(summary, f, allow_nan=False, indent=2)
        f.write('\n')
    print('complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.out)
