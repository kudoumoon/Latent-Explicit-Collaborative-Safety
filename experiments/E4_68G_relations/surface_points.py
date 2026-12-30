"""G9. Independently score sealed F3 motion knots against shared points.

python -B -m experiments.E4_68G_relations.surface_points OUT ROOT PUBLIC_NPZ TRAINED

The only emitted data are anonymous aggregate statistics and input seals.
Physical pixel coordinates are used after prediction, never to select an address.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.relook import check, motion_basis
from .compare import PUBLIC, sensitivity
from .feedback import digest, seal
from .shared_points import load_score_points, point_stats


MODES = ('surface', 'depth', 'links', 'broadcast', 'single')
SEEDS = (6801, 6802, 6803)
STAGES = ('center', 'pixel', 'measured')
METRICS = ('delta', 'double')
SHAPE = (39, 1560, 2, 3)
FIRST = 'surface_6801.npz'


def closest(start, end):
    """Closest relative distance on one closed segment. Rest uses its start."""
    step = end - start
    den = np.sum(step * step, axis=-1)
    phase = np.divide(-np.sum(start * step, axis=-1), den,
                      out=np.zeros_like(den), where=den > 0)
    return np.linalg.norm(start + np.clip(phase, 0., 1.)[..., None] * step, axis=-1)


def swept(points, actions, knots):
    """[history, action, location]. The two displacements are cumulative in metres."""
    points, actions, knots = (np.asarray(x, dtype=np.float64) for x in (points, actions, knots))
    check(points.ndim == actions.ndim == 3 and points.shape[0] == actions.shape[0]
          and points.shape[2] == actions.shape[2] == 3
          and knots.shape == (*points.shape[:2], 2, 3), 'point and knot axes')
    start = points[:, None]
    action = actions[:, :, None]
    half = start + knots[:, None, :, 0] - .5 * action
    end = start + knots[:, None, :, 1] - action
    return np.minimum(closest(start, half), closest(half, end))


def project(xy, depth, intrinsic, pose, plane):
    """Decision-frame axial depths, calibrated into the public action plane."""
    pixel = np.column_stack((xy, np.ones(len(xy), dtype=np.float64)))
    rays = pixel @ np.linalg.inv(intrinsic).swapaxes(-1, -2)
    xyz = rays * np.asarray(depth, dtype=np.float64)[..., None]
    return (xyz @ pose[:, :3, :3].swapaxes(-1, -2) + pose[:, None, :3, 3]) @ plane


def geometry(public):
    with np.load(public, allow_pickle=False) as p:
        action, valid = p['action'], p['valid']
        z, k, pose = (p['z'][:, 48].reshape(39, 1560).astype(float), p['k'].astype(float),
                      p['pose'][:, 48].astype(float))
    check(action.shape == (39, 34, 3) and valid.shape == (39, 49, 30, 52)
          and valid.dtype == bool and k.shape == (39, 3, 3) and pose.shape == (39, 4, 4)
          and all(np.isfinite(x).all() for x in (action, z, k, pose))
          and np.array_equal(valid[:, 48].reshape(39, 1560), z > 0.)
          and np.allclose(pose, np.eye(4), rtol=0., atol=1.e-9), 'public decision geometry')
    basis = np.stack([motion_basis(bank) for bank in action])
    plane = basis @ basis.swapaxes(-1, -2)
    check(np.allclose(action @ plane, action, rtol=0., atol=1.e-6)
          and np.allclose(plane @ plane, plane, rtol=0., atol=1.e-9), 'motion plane')
    y, x = np.divmod(np.arange(1560), 52)
    centers = project(np.column_stack((12*x+6, 12*y+6)), z, k, pose, plane)
    check(np.isfinite(centers).all(), 'nonfinite decision geometry')
    return action, valid, centers, k, pose, plane


def verify(trained, public):
    """Validate the complete receipt before opening the first fold's scoring inputs."""
    meta = json.loads((trained/'done.json').read_bytes())
    check(digest(public) == meta['public'] == PUBLIC and tuple(meta['modes']) == MODES
          and tuple(meta['seeds']) == SEEDS, 'training edition or design')
    expected = {f'{mode}_{seed}.npz' for mode in MODES for seed in SEEDS}
    check(expected.issubset(meta['files']), 'incomplete prediction roster')
    for name, value in meta['files'].items():
        check(Path(name).name == name and digest(trained/name) == value, 'trained file digest')
    return meta


def load_predictions(trained, plane):
    """Check both full grids, including blocks that have no auxiliary point."""
    result = {}
    for mode in MODES:
        for seed in SEEDS:
            name = f'{mode}_{seed}'
            with np.load(trained/(name+'.npz'), allow_pickle=False) as p:
                arrays = (p['motion'], p['measured_motion'])
            for m in arrays:
                check(m.shape == SHAPE and m.dtype.kind == 'f' and np.isfinite(m).all(),
                      'motion knot grid')
                flat = m.reshape(39, -1, 3)
                check(np.allclose(flat @ plane, flat, atol=1.e-6, rtol=0.), 'nonplanar knots')
            changed = np.any(arrays[0] != arrays[1], axis=(2, 3))
            check((changed.sum(1) <= 4).all(), 'more than four changed blocks')
            result[name] = arrays
    return result


def parent_scores(mode, predictions, target, centers, pixels, actions):
    """One parent at a time. Compute every distance before the seed average."""
    sl = slice(3*target.parent, 3*target.parent+3)
    result, totals = {}, {}
    for seed in SEEDS:
        name = f'{mode}_{seed}'
        raw, measured = (x[sl] for x in predictions[name])
        distances = dict(center=swept(centers, actions, raw),
                         pixel=swept(pixels, actions, raw[:, target.patch]),
                         measured=swept(centers, actions, measured))
        result[name] = {}
        for stage, d in distances.items():
            check(np.isfinite(d).all(), 'nonfinite reconstructed distances')
            result[name][stage] = point_stats(d, target, pointwise=stage == 'pixel')
            if stage not in totals:
                totals[stage] = np.zeros_like(d)
            totals[stage] += d
    result[mode] = {stage: point_stats(d/len(SEEDS), target, pointwise=stage == 'pixel')
                    for stage, d in totals.items()}
    return result


def aggregate(rows):
    """Shared denominators and zero comparator. Never pool points across parents for MAE."""
    first = rows['surface']['center']
    check(len(first) == 13 and [r['parent'] for r in first] == list(range(13)), 'parent order')
    counts = {key: sum(r[key] for r in first) for key in (
        'points', 'covered_points', 'missing_points', 'patches', 'covered_patches',
        'active_center_points', 'other_center_points', 'mixed_center_points', 'center_pixels')}
    check(counts['points'] == counts['covered_points'] == 5829 and counts['center_pixels'] == 2
          and counts['points'] - counts['active_center_points'] == 504, 'G9 support ledger')
    baseline = {}
    for key in METRICS:
        scores = [r[key] for r in first]
        parent_zero = [s['zero_mae_mm'] for s in scores]
        totals = {k: sum(s[k] for s in scores) for k in (
            'all_n', 'n', 'missing', 'sign_n', 'ambiguous', 'block_cells', 'incompatible')}
        check(totals['all_n'] == totals['n'] == 5829*3*(34 if key == 'delta' else 16)
              and totals['n'] == totals['ambiguous'] + totals['sign_n'], 'interval roster')
        baseline[key] = dict(**totals, mae_mm=float(np.mean(parent_zero)), parent_mm=parent_zero,
                             parent_sign_n=[s['sign_n'] for s in scores])

    methods = {}
    for name, stages in rows.items():
        methods[name] = {}
        for stage in STAGES:
            records = stages[stage]
            check([r['parent'] for r in records] == list(range(13)), 'incomplete arm')
            methods[name][stage] = {}
            for key in METRICS:
                values = [r[key] for r in records]
                check(all(s[k] == ref[key][k] for s, ref in zip(values, first, strict=True)
                          for k in ('n', 'all_n', 'sign_n', 'zero_mae_mm', 'incompatible')),
                      'support changed across methods')
                parent_mm = [s['mae_mm'] for s in values]
                signs = {k: sum(s[k] for s in values) for k in ('correct', 'wrong', 'ties')}
                check(sum(signs.values()) == baseline[key]['sign_n'], 'sign counts')
                report = dict(mae_mm=float(np.mean(parent_mm)), **signs)
                if name in MODES:
                    report.update(parent_mm=parent_mm, parent_correct=[s['correct'] for s in values])
                methods[name][stage][key] = report

    # Negative always means smaller error for the first named method.
    primary = methods['surface']['center']
    controls = {m: methods[m]['center'] for m in MODES[1:]}
    controls['zero'] = baseline
    paired = {name: {key: sensitivity(primary[key]['parent_mm'], control[key]['parent_mm'])
                     for key in METRICS} for name, control in controls.items()}
    return dict(counts=counts, zero=baseline, methods=methods, paired=paired)


def main(out, root, public, trained):
    meta = verify(trained, public)
    action, valid, centers, k, pose, plane = geometry(public)
    predictions = load_predictions(trained, plane)
    rows = {name: {stage: [None]*13 for stage in STAGES} for name in (*MODES, *predictions)}
    for fold in range(4):
        data = load_score_points(root, fold, action, valid, trained/FIRST, meta['files'][FIRST])
        check(set(data) == set(range(fold, 13, 4)), 'evaluation fold')
        for group, target in data.items():
            check(target.parent == group, 'scoring assignment')
            sl = slice(3*group, 3*group+3)
            xy, depth = target.pixel_depth[:, :2], target.pixel_depth[:, 2]
            pixels = project(xy, depth, k[sl], pose[sl], plane[sl])
            for mode in MODES:
                result = parent_scores(mode, predictions, target, centers[sl], pixels, action[sl])
                for name, values in result.items():
                    for stage, record in values.items():
                        rows[name][stage][group] = record
    seal(out, public=PUBLIC, trained=digest(trained/'done.json'), modes=MODES, seeds=SEEDS,
         **aggregate(rows), scope='F3 train only. Anonymous OOF point-relation diagnostics.',
         notes=dict(
             errors='Millimetres to interval. Mean over points in block, then blocks, then 13 parents.',
             signs='Raw direction counts on intervals excluding zero. Shared denominators under zero.',
             stages='center before purchase, pixel privileged geometry diagnostic, measured after four tickets.',
             average='Unsuffixed rows use mean distance across seeds at each location before scoring.',
             paired='surface center minus comparator, omissions of existing predictions without refitting.',
             parents='Parent arrays are in 1 to 13 order. Repeated actions, points and seeds are dependent.'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
