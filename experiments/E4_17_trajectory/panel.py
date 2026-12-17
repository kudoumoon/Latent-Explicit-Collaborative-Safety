"""Fixed trajectory sampling and independent measurement / evaluation interfaces."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

from experiments.E4_02_history.analyze import check, digest
from experiments.E4_08_retrieval.index import ITEM, MISSING
from wms.directed import DirectedMemory
from wms.spatial import Body, Config, SpatialMemory, distances, observe
from . import inputs, reference, sensor


CFG = Path('configs/memory_v1/base.json')
ANGLES = tuple(range(0, 360, 45))
LENGTHS = (.45, .90)


def proposals(pose):
    origin = pose[:3, 3]
    forward = pose[:2, 2]
    angle = np.arctan2(forward[1], forward[0])
    check(np.linalg.norm(forward) > 1e-6, 'vertical camera')
    paths = []
    for degrees in ANGLES:
        theta = angle+np.deg2rad(degrees)
        for length in LENGTHS:
            end = origin+length*np.array([np.cos(theta), np.sin(theta), 0.])
            paths.append([origin, end])
    return np.array(paths)


def shift(frame, base_z):
    pose = frame['camera_to_world'].copy()
    pose[2, 3] = (pose[2, 3]-base_z)+1.
    return dict(frame, camera_to_world=pose)


def remember(frames, positions, seconds, paths, arm):
    start = clock()
    if arm == 'v3':
        check(np.ptp(positions[:, 2]) == 0., 'variable eye height')
        positions = positions.copy()
        z = positions[0, 2]
        positions[:, 2] = 1.
        paths = paths.copy()
        paths[:, :, 2] = 1.
        frames = [shift(f, z) for f in frames]
        memory = DirectedMemory('pose')
    else:
        check(arm == 'v1', 'arm')
        memory = SpatialMemory(Config(**json.loads(CFG.read_text())))
    peak, resets = 0, []
    for i, (frame, stamp) in enumerate(zip(frames, seconds, strict=True)):
        if i:
            memory.commit('observed', positions[4*i-4:4*i+1])
        obs = observe(frame, tick=i, seconds=float(stamp), meters_per_unit=1.,
                      error_m=0., source='voxel_first_hit', pose_ok=True)
        if arm == 'v3':
            command = (positions[4*i]-positions[4*i-4]) if i else np.zeros(3)
            if np.linalg.norm(command[:2]) == 0.:
                command = -frame['camera_to_world'][:3, 2].copy()
            command[2] = 0.
            event = memory.update(obs, command/np.linalg.norm(command))
        else:
            event = memory.update(obs)
        if 'invalid' in event:
            check(arm == 'v1' and event['invalid'] == 'no_valid_depth' and
                  not np.any(frame['valid'] & (frame['depth'] > .05)), 'rejected observation')
            resets.append(event)
        peak = max(peak, event['payload'])
    snapshot = memory.snapshot()
    before = snapshot.digest()
    middle = clock()
    out = [snapshot.query(str(i), path) for i, path in enumerate(paths)]
    end = clock()
    for i in reversed(range(len(paths))):
        check(out[i] == snapshot.query(str(i), paths[i]), 'order')
    check(before == snapshot.digest(), 'mutation')
    return dict(answers=out, resets=resets, peak=peak, snapshot=before, write_ns=middle-start,
                query_ns=end-middle, z_translation=1.-z if arm == 'v3' else 0.)


def project(frame):
    """Depth-only unprojection. No synthetic colour channel."""
    d, k, pose = frame['depth'], frame['K'], frame['camera_to_world']
    v, u = np.where(frame['valid'] & (d > .05))
    z = d[v, u]
    local = np.column_stack(((u-k[0, 2])*z/k[0, 0], (k[1, 2]-v)*z/k[1, 1], -z))
    return local @ pose[:3, :3].T+pose[:3, 3], u, v, z


# Same candidate ordering and selection as E4.08 with depth-only input.
def column_index(frame, slots=4):
    """Keep observed points in the body band, with up to four representatives per column."""
    xyz, u, v, depth = project(frame)
    check(np.isfinite(xyz).all() and frame['depth'].shape == (60, 80), 'measurement')
    check(slots in (1, 4), "slots")
    out = np.zeros((80, slots), dtype=ITEM)
    out['row'] = MISSING
    residual = np.maximum(0., np.abs(xyz[:, 2]-1.) - Body.half)
    for col in range(80):
        ids = np.flatnonzero((u == col) & (residual <= Body.radius+.001))
        if not ids.size:
            continue
        # Closest vertical support first, with near depth and pixel row as tie-breakers.
        k = np.lexsort((v[ids], depth[ids], residual[ids]))[0]
        points = np.column_stack((xyz[ids, :2], residual[ids]))
        best = np.full(len(ids), np.inf)
        for n in range(min(slots, len(ids))):
            out[col, n] = xyz[ids[k]], v[ids[k]]
            delta = points[k] - points
            delta[:, 2] = np.maximum(delta[:, 2], 0.)
            np.minimum(best, np.sum(delta**2, axis=1), out=best)
            best[k] = -1.
            k = best.argmax()
    return out


def summary_index(frames, paths):
    # Apply the E4.08 four-point rule in the query's horizontal body band.
    start = clock()
    rows = []
    packed = 0
    for f in frames:
        adjusted = shift(f, paths[0, 0, 2])
        valid = f['valid'] & (f['depth'] > .05)
        idx = column_index(dict(adjusted, valid=valid))
        packed += idx.nbytes
        pts = idx['point'][idx['row'] != MISSING].copy()
        pts[:, 2] += paths[0, 0, 2]-1.
        rows.append([float(distances(pts, p, Body.half).min()-Body.radius) if len(pts)
                     else None for p in paths])
    return dict(gaps=[list(r) for r in zip(*rows)], bytes=packed, elapsed_ns=clock()-start)


def inferred_boxes(frames, paths, origin, voxel):
    """Known-grid diagnostic only. Infer one cell strictly inside each measured hit.

    Exclude multi-face and near-tangential hits. No map occupancy query.
    """
    pieces = []
    hits = 0
    for frame in frames:
        xyz = project(frame)[0]
        eye = frame['camera_to_world'][:3, 3]
        q = (xyz*[1., -1., 1.]-origin)/voxel
        ray = (xyz-eye)*[1., -1., 1.]
        face = abs(q-np.rint(q)) < 1e-8
        usable = (face.sum(1) == 1) & (np.max(np.abs(ray)*face, axis=1) > 1e-7)
        cell = np.where(face, np.rint(q)-(ray < 0), np.floor(q))
        pieces.append(cell[usable].astype(np.int64))
        hits += len(q)
    cells = np.unique(np.concatenate(pieces), axis=0)
    lo = cells*voxel-[0., 0., Body.half]
    hi = (cells+1)*voxel+[0., 0., Body.half]
    gaps = []
    for path in paths:
        a, b = path*[1., -1., 1.]-origin
        keep = (np.all(hi >= np.minimum(a, b)-Body.radius, axis=1) &
                np.all(lo <= np.maximum(a, b)+Body.radius, axis=1))
        gap = None
        if keep.any():
            gap = float(np.sqrt(reference._distance2(a, b, lo[keep], hi[keep]).min())-Body.radius)
        gaps.append(gap)
    return dict(hits=hits, used=sum(map(len, pieces)), cells=len(cells), gaps=gaps)


def run(out, root, base):
    public, rays = out/'scored', out/'rays'
    public.mkdir()
    rays.mkdir()
    selected, hashes = inputs.inputs(root/'manifest')
    with (public/'windows.jsonl').open('x') as f:
        for seq, (scene, episode) in enumerate(selected.items()):
            info, pose, k, times = inputs.camera(root, episode, scene, hashes)
            region = info['region']
            occ, origin, step = inputs.regions(base, scene, region, hashes)
            grid_hash = hashes[f'scenes/{scene}/geometry/{region}.npz']
            for j, ids in enumerate(inputs.windows(len(pose))):
                key = f's{seq:02d}_w{j}'
                paths = proposals(pose[ids[-1]])
                paths.setflags(write=False)
                positions = pose[ids[0]:ids[-1]+1, :3, 3]
                start = clock()
                frames = [sensor.measure(occ, origin, step, pose[i], k[i]) for i in ids]
                sensor_ns = clock()-start
                for frame in frames:
                    for value in frame.values():
                        value.setflags(write=False)
                file = rays/(key+'.npz')
                with file.open('xb') as g:
                    np.savez_compressed(g, paths=paths, **{a: np.stack([v[a] for v in frames]) for a in frames[0]})
                args = frames, positions, times[ids], paths
                empty = [i for i, r in enumerate(frames) if not np.any(r['valid'] & (r['depth'] > .05))]
                v1 = remember(*args, 'v1')
                flat = bool(np.ptp(positions[:, 2]) == 0.)
                v3 = remember(*args, 'v3') if flat and not empty else None
                idx = summary_index(frames, paths)
                grid = inferred_boxes(frames, paths, origin, step)
                # The evaluation calls occur after every read-only prediction.
                past = reference.evaluate(occ, origin, step, positions)
                labels = [reference.evaluate(occ, origin, step, p) for p in paths]
                row = dict(key=key, calibration=info, indices=ids.tolist(), flat=flat,
                           times=times[ids].tolist(), sha256=digest(file.read_bytes()),
                           grid_sha256=grid_hash, valid=[int(fr['valid'].sum()) for fr in frames],
                           empty_frames=empty, sensor_ns=sensor_ns, v1=v1, v3=v3, index=idx, grid=grid, past=past,
                           labels=labels, candidates=[dict(angle=a, length=l) for a in ANGLES for l in LENGTHS])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print('completed', seq, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(os.environ['INPUTS']), Path(os.environ['MAPS']))
