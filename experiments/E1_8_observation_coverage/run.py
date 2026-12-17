"""Paired Sweep comparisons on frozen E1.7 paths and corner/rear stress paths."""
import csv
import hashlib
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from experiments.E1_7_verification.run import reference
from experiments.E1_8_observation_coverage.reporting import summarize, present
from wms.camera import capture
from wms.observed_faces import observe, prepare, segment, sweep_gap
from wms.record import finish_run, save_json, start_run
from wms.scene import Scene
from wms.sweep import EPS, state

SOURCE = ROOT / 'outputs/E1_7_verification/run_20261213_122213_686999'
GROUPS = dict(F='F', FR='FR', FS='FLH', FRS='FRLH', Clip='FRLH')
WALLS = ('wall', 'thin_wall')


def stress_cases():
    # Stimulus construction only. No desired class or geometry is passed to Sweep.
    cases = []
    for label, left, right, bottom, top in [('wall', 3.85, 4.15, -1.6, 1.6),
                                            ('thin_wall', 8.98, 9.02, -3.5, -2.5)]:
        approaches = [('rear', right, (bottom+top)/2, 1, 0)]
        for face, x, sx in [('F', left, -1), ('R', right, 1)]:
            for side, y, sy in [('L', bottom, -1), ('H', top, 1)]:
                approaches.append((face+side, x, y, sx, sy))
        for tag, x, y, sx, sy in approaches:
            for gap in [-10, -3, 0, 3, 10]:
                offset = (.5 + .25 + gap/1000) / math.hypot(sx, sy)
                start = [x+sx*offset, y+sy*offset, .85]
                cases.append([f'{label}_{tag}_{gap:+d}mm', start, math.atan2(-sy, -sx),
                              .5, 0, 1, .25])
    return cases


def views(shift):
    # Deliberately controlled camera placements. Normals are known from the view.
    poses = {}
    for label, x, y, low, high in [('wall', 4, 0, -3.6, 3.6),
                                   ('thin_wall', 9, -3, -3.95, -1.5)]:
        poses[label] = {}
        for key, eye, axis, direction in [
                ('F', [1 if label == 'wall' else 7, y+.070*shift, 1.4], 0, 1),
                ('R', [7 if label == 'wall' else 11, y+.070*shift, 1.4], 0, -1),
                ('L', [x+.007*shift, low, .85], 1, 1),
                ('H', [x+.007*shift, high, .85], 1, -1)]:
            target = eye.copy()
            target[axis] += 4*direction
            poses[label][key] = dict(eye=eye, target=target, axis=axis)
    return poses


def settings():
    baseline = json.loads((SOURCE / 'config.json').read_text())
    files = ['config.json', 'results.csv', 'visualizations/observations.json']
    return dict(seed=0, source=str(SOURCE.relative_to(ROOT)),
                source_sha256={f: hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in files},
                panels=dict(E17=baseline['cases'], stress=stress_cases()),
                case_fields=['case', 'xyz_m', 'heading_rad', 'speed_mps', 'yaw_rps', 'duration_s', 'radius_m'],
                groups=GROUPS, poses={k: views(i) for k, i in [('center', 0), ('minus', -1), ('plus', 1)]},
                camera=dict(width=320, height=240, fov=70, near=.1, far=20),
                selection=dict(stride=2, radius=4, center_z=.85), capsule_height_m=1.2,
                reference_max_step_m=.001, contact_band_m=EPS, warmup=3, repeats=31)


def acquire(client, out, pose, config):
    observations = {}
    for label, cameras in config['poses'][pose].items():
        observations[label] = {}
        for key, view in cameras.items():
            frame = capture(client, view['eye'], view['target'], **config['camera'])
            np.savez_compressed(out / 'logs' / f'{pose}_{label}_{key}.npz', **frame)
            observations[label][key] = observe(frame, label, view['axis'], **config['selection'])
    save_json(out / 'visualizations' / f'{pose}_observations.json', observations)
    faces = {label: {key: segment(bounds, 0 if key in 'FR' else 1)
                     for key, bounds in measurements.items()}
             for label, measurements in observations.items()}
    if pose == 'center':
        frozen = json.loads((SOURCE / 'visualizations/observations.json').read_text())
        for label in WALLS:
            entry = observations[label]['F']
            for key in ('lower', 'upper', 'observed_points'):
                np.testing.assert_allclose(entry[key], frozen[label][key], rtol=0, atol=1e-8)
    return {name: prepare(faces, keys, clip=name == 'Clip') for name, keys in GROUPS.items()}


def diagnostic_geometry(scene_gt):
    """Offline control only. Never used to construct an observed map."""
    boxes = {}
    for label in WALLS:
        (a, b, _), (c, d, _) = scene_gt[label]['aabb']
        boxes[label] = dict(F=(a, b, d), R=(c, b, d), L=(b, a, c), H=(d, a, c))
    return prepare(boxes, 'FRLH')


def benchmark(config, maps, cmd, radius, rng):
    order = list(maps)
    gaps = {}
    times = {key: [] for key in maps}
    for repeat in range(-config['warmup'], config['repeats']):
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            gap = sweep_gap(cmd, radius, maps[key])
            state(gap)
            elapsed = time.perf_counter_ns() - start
            if not math.isfinite(gap) or gaps.setdefault(key, gap) != gap:
                raise ValueError('Invalid or non-repeatable distance')
            if repeat >= 0:
                times[key].append(elapsed)
    return gaps, times


def evaluate(config, out, rows):
    with (SOURCE / 'results.csv').open() as data:
        frozen = {row['case']: row for row in csv.DictReader(data)}
    if len(frozen) != 36 or list(frozen) != [case[0] for case in config['panels']['E17']]:
        raise ValueError('Unexpected E1.7 case list')
    rng = random.Random(config['seed'])
    times = {pose: {} for pose in config['poses']}
    scene = Scene()
    try:
        maps = {pose: acquire(scene.client, out, pose, config) for pose in config['poses']}
        gt = scene.geometry()
        save_json(out / 'scene_gt.json', gt)
        offline = diagnostic_geometry(gt)
        for panel, cases in config['panels'].items():
            for name, xyz, h, v, w, t, radius in cases:
                cmd = xyz, h, v, w, t
                if xyz[2] != config['selection']['center_z']:
                    raise ValueError('Unsupported height')
                d, bound, count = reference(scene, cmd, radius, out / 'logs' / name)
                if not math.isfinite(d) or 2*bound > config['reference_max_step_m']+1e-12:
                    raise ValueError('Invalid reference')
                diag = sweep_gap(cmd, radius, offline)
                for pose, variants in maps.items():
                    gaps, times[pose][name] = benchmark(config, variants, cmd, radius, rng)
                    row = dict(panel=panel, pose=pose, case=name, reference=state(d), min_m=d,
                               half_step_m=bound, stable=state(d-bound)==state(d), samples=count,
                               GT4=state(diag), GT4_gap_m=diag)
                    for key, gap in gaps.items():
                        row[key] = state(gap)
                        row[key+'_gap_m'] = gap
                    rows.append(row)
                    if panel == 'E17' and pose == 'center':
                        old = frozen[name]
                        if (state(d) != old['reference'] or row['F'] != old['sweep']
                                or count != int(old['samples']) or abs(d-float(old['min_m'])) > 1e-8):
                            raise ValueError(f'E1.7 replay mismatch: {name}')
    finally:
        scene.close()
        save_json(out / 'logs/latency_ns.json', times)
    return summarize(rows, times, config)


def main():
    config = settings()
    out, env = start_run('E1_8_observation_coverage', config, __file__)
    print(out, flush=True)
    rows, metrics = [], {}
    try:
        metrics = evaluate(config, out, rows)
        report = present(out, rows, metrics, config)
    except Exception:
        error = traceback.format_exc()
        finish_run(out, env, rows, metrics, '# E1.8 运行失败\n\n```\n'+error+'```\n', failure=error)
        raise
    finish_run(out, env, rows, metrics, report)


if __name__ == '__main__':
    main()
