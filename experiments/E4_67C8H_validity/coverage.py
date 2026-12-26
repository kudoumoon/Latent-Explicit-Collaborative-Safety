"""Explain V3 free-cell gaps. All-history unions are offline ceilings, never policies."""
import numpy as np

from experiments.E4_67C8G_memory import v3
from wms.directed import DirectedMemory
from wms.spatial import (Body, Observation, _key, _target_cells, distances,
                         equal_volume_radius)

GAPS = ('never_seen', 'invalid_only', 'no_clearance', 'outside_domain',
        'exit', 'expired', 'conflict', 'multiple')


def project(xyz, pose, k, image):
    """Match the V3 optical near plane, nearest pixel and free-depth margin."""
    q = (xyz-pose[:3, 3]) @ pose[:3, :3]
    z = -q[:, 2]
    u = np.rint(k[0, 0]*q[:, 0]/np.maximum(z, .05)+k[0, 2]).astype(int)
    v = np.rint(-k[1, 1]*q[:, 1]/np.maximum(z, .05)+k[1, 2]).astype(int)
    h, w = image.shape
    front = z > .05
    seen = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = np.zeros(len(z))
    d[seen] = image[v[seen], u[seen]]
    valid = seen & (d > .05) & (d < 100.)
    return front, seen, valid, valid & (d-z >= .01), valid & (abs(d-z) < .01)


def update(stamp, last_loss, tick, eligible, clear, blocked, ttl):
    """Track just the required centres; retain the last present-to-missing transition."""
    causes = (~eligible).astype(int) + 2*(tick-stamp > ttl) + 4*blocked
    lost = (stamp >= 0) & (causes != 0)
    last_loss[lost] = causes[lost]
    stamp[lost] = -1
    stamp[eligible & clear] = tick


def analyze(k, world, clock, depth, moves):
    """Return count fields keyed by non-STOP action. Reference axes match C8-G5."""
    v3.check(len(world) == len(clock) == len(depth) and
             np.allclose(world[-1, :3, 3], 0.), 'source shape and origin')
    poses = v3.start_frame(world)
    v3.check(abs(poses[:, 2, 3]).max() <= 1e-6, 'V3 height')
    poses[:, 2, 3] = 1.
    small_k, sub = v3.reduced(k, depth)
    valid = (sub > .05) & (sub < 100.)
    v3.check(valid.any((1, 2)).all(), 'V3 measurements')
    mem = DirectedMemory('pose')
    cfg = mem.snapshot().config
    v3.check(cfg.conflict and cfg.step == .15 and cfg.ttl == 24 and cfg.radius == 2.25,
             'frozen V3')
    body = Body()
    start = poses[-1, :3, 3]
    paths = {str(a): np.stack((start, start+np.r_[moves[a], 0.])) for a in v3.ACTIONS}
    required = {a: _target_cells(p, body, cfg.step) for a, p in paths.items()}
    cells = np.unique(np.concatenate(list(required.values())), axis=0)
    keys = _key(cells)
    xyz = cells*cfg.step
    at_start = distances(xyz, np.stack((start, start)), body.half) <= body.radius+1e-10
    traversed = distances(xyz, poses[:, :3, 3], body.half) <= body.radius+1e-10
    v3.check((~at_start | traversed).all(), 'start within observed trajectory')
    front, seen, valid_ray, clear, native, native_seen = np.zeros((6, len(keys)), bool)
    stamp = np.full(len(keys), -1, dtype=int)
    loss = np.zeros(len(keys), dtype=int)
    # The requested target cells never enter DirectedMemory.update or modify a pose.
    for tick, pose in enumerate(poses):
        eye = pose[:3, 3]
        if tick:
            mem.commit(str(tick), poses[tick-1:tick+1, :3, 3])
            delta = eye[:2]-poses[tick-1, :2, 3]
        if not tick or np.linalg.norm(delta) == 0.:
            delta = -pose[:2, 2]
        v3.check(np.linalg.norm(delta) > 0, 'V3 heading')
        cmd = np.r_[delta/np.linalg.norm(delta), 0.]
        obs = Observation(tick, float(clock[tick]), sub[tick], valid[tick], small_k,
                          pose, 1., 0., 'V11-native-z-centres', True)
        mem.update(obs, cmd)
        state = mem.snapshot()
        path = np.stack((eye, eye+.9*cmd))
        radius = equal_volume_radius(cfg.radius, np.linalg.norm(path[1]-path[0]))
        eligible = distances(xyz, path) <= radius
        f, s, ok, supported, blocked = project(xyz, pose, small_k, sub[tick])
        _, view, _, dense, _ = project(xyz, pose, k, depth[tick])
        front |= f
        seen |= s
        valid_ray |= ok
        clear |= supported
        native |= dense
        native_seen |= view
        update(stamp, loss, tick, eligible, supported, blocked, cfg.ttl)
        # Reconstruct every V3 witness time for this union, including absent cells.
        ids, src, dst = np.intersect1d(keys, _key(state.free['cell']), return_indices=True)
        audit = np.full(len(keys), -1, dtype=int)
        audit[src] = state.free['t'][dst]
        v3.check(len(ids) == (stamp >= 0).sum() and np.array_equal(audit, stamp),
                 'V3 per-tick evidence provenance')
    present = stamp >= 0
    dropped = ~present & (loss > 0)
    union = native | clear
    masks = dict(never_seen=~seen, invalid_only=seen & ~valid_ray,
                 no_clearance=valid_ray & ~clear, outside_domain=clear & ~present & ~dropped,
                 exit=dropped & (loss == 1), expired=dropped & (loss == 2),
                 conflict=dropped & (loss == 4), multiple=dropped & (loss > 0) &
                 ((loss & (loss-1)) != 0))
    v3.check(np.array_equal(sum(masks.values()), (~present).astype(int)), 'gap partition')
    masks.update(present=present, missing=~present, start=at_start,
                 missing_start=~present & at_start, missing_extra=~present & ~at_start,
                 never_front=~front, native_never_seen=~native_seen, native_missing=~native,
                 sampled_missing=~clear, union_missing=~union, union_missing_extra=~union & ~at_start,
                 union_missing_new=~union & ~traversed, new=~traversed,
                 missing_new=~present & ~traversed, union_never_seen_new=~traversed & ~(seen | native_seen))
    result = {}
    for a, wanted in required.items():
        idx = np.isin(keys, _key(wanted))
        row = {key: int(v[idx].sum()) for key, v in masks.items()}
        q = state.query(a, paths[a])
        row['required'] = len(wanted)
        v3.check(q['required'] == row['required'] == int(idx.sum()) and
                 q['missing'] == row['missing'], 'V3 query gaps')
        result[a] = row
    return result
