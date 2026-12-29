"""Necessary visibility tests, never free-space certification."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_17_trajectory.score import reasons
from wms.spatial import Body, Config, _frame, _target_cells, _validate, distances, observe

REF = Path('outputs/E4_17_trajectory/run_20261217_121556_882776')
CFG = Path('configs/memory_v1/base.json')


def yaw_bank(rotation):
    a = np.deg2rad(np.arange(0, 360, 45))
    c, s = np.cos(a), np.sin(a)
    z, u = np.zeros_like(c), np.ones_like(c)
    r = np.array([[c, -s, z], [s, c, z], [z, z, u]]).transpose(2, 0, 1)
    return r @ rotation


def project(v, k, rotation):
    q = v @ rotation
    z = -q[:, 2]
    u = np.rint(k[0, 0]*q[:, 0]/np.maximum(z, .05)+k[0, 2])
    w = np.rint(-k[1, 1]*q[:, 1]/np.maximum(z, .05)+k[1, 2])
    seen = (z > .05) & (u >= 0) & (u < 80) & (w >= 0) & (w < 60)
    return seen, z


def chord_limit(k, rotation):
    rx = max(abs(k[0, 2]+.5), abs(79.5-k[0, 2]))/k[0, 0]
    ry = max(abs(k[1, 2]+.5), abs(59.5-k[1, 2]))/k[1, 1]
    singular = np.linalg.svd(rotation, compute_uv=False)
    extra = 4*np.max(np.abs(singular-1))
    return float(2*np.sin(np.arctan(np.hypot(rx, ry)))+extra), float(max(singular))


def required(v, limit, scale):
    if not len(v):
        return 'already', None, None
    norm = np.linalg.norm(v, axis=1)
    nearest = float(norm.min()*scale)
    if nearest < .05-1e-10:
        return 'near', nearest, None
    unit = v/norm[:, None]
    chord = float(np.sqrt(max(0., 2.-2.*np.min(unit@unit.T))))
    return 'wide' if chord > limit+1e-10 else 'possible', nearest, chord


def view_gaps(v, k, bank, direction):
    forward = -bank[:, :2, 2]
    lengths = np.linalg.norm(forward, axis=1)*np.linalg.norm(direction)
    check(lengths.min() > 1e-10, 'undefined heading')
    facing = int(np.argmax((forward@direction)/lengths))
    remaining = []
    for r in bank:
        seen, depth = project(v, k, r)
        remaining.append(int((~(seen & (3.-depth >= .01))).sum()))
    return remaining, facing


def window(file, ref, cfg, old):
    check(digest(file.read_bytes()) == ref['sha256'], 'frame archive')
    with np.load(file, allow_pickle=False) as raw:
        paths = raw['paths']
        frames = {k: raw[k] for k in raw.files if k != 'paths'}
    check(paths.shape == (16, 2, 3) and np.isfinite(paths).all() and
          frames['depth'].shape == frames['valid'].shape == (13, 60, 80) and
          frames['camera_to_world'].shape == (13, 4, 4) and frames['K'].shape == (13, 3, 3),
          'frame shapes')
    terminal = frames['camera_to_world'][-1]
    eye, k, rot = terminal[:3, 3], frames['K'][-1], terminal[:3, :3]
    check(np.all(paths[:, 0] == eye) and np.all(paths[:, 1, 2] == eye[2]), 'same origin')
    bank = yaw_bank(rot)
    limit, scale = chord_limit(k, rot)
    all_cells = [_target_cells(p, Body(), cfg.step) for p in paths]
    cells, idx = np.unique(np.concatenate(all_cells), axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    xyz = cells*cfg.step
    known = np.zeros(len(xyz), dtype=bool)
    for t in range(13):
        frame = {key: x[t] for key, x in frames.items()}
        obs = observe(frame, tick=t, seconds=t/4, meters_per_unit=1., error_m=0.,
                      source='voxel_first_hit', pose_ok=True)
        check(not _validate(obs) and np.all(np.isfinite(obs.depth)) and
              np.all((obs.depth >= 0) & (obs.depth <= 3.)) and
              np.array_equal(obs.valid, obs.depth > 0), 'observation')
        _, fn = _frame(obs, cfg)
        seen, ok, pixel, delta = fn(xyz)
        local = obs.camera_to_world
        visible, depth = project(xyz-local[:3, 3], obs.K, local[:3, :3])
        check(np.array_equal(seen, visible) and
              np.array_equal(delta, obs.depth.ravel()[pixel]-depth), 'projection')
        known |= ok & (delta >= .01)
    rows = []
    start = 0
    for i, cells_i in enumerate(all_cells):
        ids = idx[start:start+len(cells_i)]
        start += len(ids)
        check(np.array_equal(cells[ids], cells_i), 'inverse index')
        missing = xyz[ids[~known[ids]]]
        inside = distances(missing, np.array([eye, eye]), Body.half) <= Body.radius+1e-10
        v = missing-eye
        result, near, width = required(v, limit, scale)
        left, facing = view_gaps(v, k, bank, paths[i, 1, :2]-eye[:2])
        check(min(left) > 0 or result in ('already', 'possible'), 'necessary bound')
        rows.append(dict(key=ref['key'], candidate=i, required=len(ids), missing=len(v),
                         start_missing=int(inside.sum()), bound=result, near=near, width=width,
                         limit=limit, remaining=left, facing=facing))
    # Attach evaluation fields only after the geometric calculation.
    for i, (row, valid) in enumerate(zip(rows, reasons(ref), strict=True)):
        row.update(reason=valid, truth=ref['labels'][i], v1=ref['v1']['decisions'][i])
        original = old['v1']['answers'][i]
        check(original['decision'] == row['v1'], 'decision mismatch')
        if original['required'] is None:
            check(original['missing'] is None and original['reason'] == 'no_valid_depth', 'invalid frame')
        else:
            check(original['required'] == row['required'] and
                  row['missing'] <= original['missing'], 'old support not included')
        row.update(old_missing=original['missing'], old_reason=original['reason'])
        check(row['v1'] != 'PASS' or row['missing'] == 0, 'historical upper bound')
    return rows


def counts(rows):
    gaps = [r for r in rows if r['missing']]
    possible = [r for r in gaps if min(r['remaining']) == 0]
    return dict(n=len(rows), scenes=len({r['key'][:3] for r in rows}),
                status=dict(Counter(r['bound'] for r in rows)),
                eight=len(possible), eight_scenes=len({r['key'][:3] for r in possible}),
                facing=sum(r['remaining'][r['facing']] == 0 for r in possible),
                views=dict(Counter(r['remaining'].count(0) for r in gaps)))


def summarize(rows):
    check(len(rows) == 2816 and len({(r['key'], r['candidate']) for r in rows}) == 2816, 'panel')
    valid = [r for r in rows if r['reason'] == 'valid']
    table = Counter(r['truth']+'_'+r['v1'] for r in valid)
    check(table == {'FREE_PASS': 7, 'FREE_UNKNOWN': 2616, 'PENETRATION_UNKNOWN': 29,
                    'PENETRATION_REJECT': 82}, 'E4.17 totals')
    main = [r for r in valid if r['truth'] == 'FREE' and r['v1'] == 'UNKNOWN']
    groups = dict(complete=[r for r in main if not r['missing']],
                  start=[r for r in main if r['start_missing']],
                  beyond=[r for r in main if r['missing'] and not r['start_missing']])
    return dict(reasons=dict(Counter(r['reason'] for r in rows)),
                valid={k: counts([r for r in valid if r['truth']+'_'+r['v1'] == k]) for k in table},
                main={k: counts(v) for k, v in groups.items()})


def run(rays, dest):
    dest.mkdir()
    cfg = Config(**json.loads(CFG.read_text()))
    check(not cfg.center_row and cfg.step == .15, 'grid')
    references = records(REF/'records.jsonl')
    check([r['key'] for r in references] == [f's{i:02d}_w{j}' for i in range(44)
                                             for j in range(4)], 'identities')
    originals = records(rays.parent/'scored/windows.jsonl')
    file = dest/'visibility.jsonl'
    with file.open('x') as out:
        for r, old in zip(references, originals, strict=True):
            check(old['key'] == r['key'] and old['sha256'] == r['sha256'], 'identity')
            for row in window(rays/(r['key']+'.npz'), r, cfg, old):
                print(json.dumps(row, allow_nan=False, separators=(',', ':')), file=out)
    with (dest/'summary.json').open('x') as out:
        print(json.dumps(summarize(records(file)), indent=2, allow_nan=False), file=out)


if __name__ == '__main__':
    run(Path(os.environ['RAYS']), Path(sys.argv[1]))
