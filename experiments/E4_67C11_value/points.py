"""C11-A1. Exhaustive observed-depth witnesses on each proposed path.

Counts are (frame, sensor sample) pairs. History excludes the last frame.
This is an offline opportunity audit. Neither old occupancy nor a change on
one ray determines current object identity, free space or a decision.
"""
import numpy as np

from wms.safemove import require
from . import v3_adapter as v3


STATES = ('outside', 'incomplete', 'occluded', 'support', 'deeper', 'lost_sweep', 'ambiguous')
OUTSIDE, INCOMPLETE, OCCLUDED, SUPPORT, DEEPER, LOST_SWEEP, AMBIGUOUS = range(len(STATES))


def _sensor(x):
    """Native depth addresses, including UE samples in full RGB coordinates."""
    k = x['K_rgb'].astype(float)
    h, w = x['depth_m'].shape[1:]
    lookup, grid = None, None
    if 'depth_uv' in x:
        uv = x['depth_uv'].astype(int).reshape(-1, 2)
        lookup = np.full((720, 1280), -1, dtype=np.int32)
        lookup[uv[:, 1], uv[:, 0]] = np.arange(len(uv))
    else:
        v, u = np.indices((h, w), dtype=np.int32)
        uv = np.column_stack((u.ravel(), v.ravel()))
        if (h, w) in v3.GRIDS:
            u0, du, v0, dv = v3.GRIDS[h, w]
            grid = np.zeros((h, w), dtype=bool)
            grid[v0:v0+60*dv:dv, u0:u0+80*du:du] = True
            require(grid.sum() == 4800, 'V3 sample grid')
            grid = grid.ravel()
    rays = np.ones((len(uv), 3))
    rays[:, :2] = (uv-k[:2, 2]) / [k[0, 0], k[1, 1]]
    return uv, rays, lookup, grid


def _neighbour_min(d):
    """Zero marks an edge or invalid pixel anywhere in the 3 by 3 footprint."""
    near = np.zeros_like(d)
    rows = np.minimum(np.minimum(d[:, :-2], d[:, 1:-1]), d[:, 2:])
    near[1:-1, 1:-1] = np.minimum(np.minimum(rows[:-2], rows[1:-1]), rows[2:])
    return near.ravel()


def _intersections(xyz, paths, origin):
    """Use padded boxes only for culling. Every segment includes both caps."""
    dz2 = np.maximum(abs(xyz[:, 2]-origin[2])-.30, 0.)**2
    hits = np.zeros((len(paths), len(xyz)), dtype=bool)
    for i, p in enumerate(paths):
        x, y = xyz[:, :2].T
        low, high = p.min(0)-.20, p.max(0)+.20
        ids = np.flatnonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1]))
        if not len(ids):
            continue
        u, v = x[ids], y[ids]
        best = np.full(len(ids), np.inf)
        for a, b in zip(p, p[1:]):
            dx, dy = b-a
            norm = dx*dx + dy*dy
            if not norm:
                continue
            q, r = u-a[0], v-a[1]
            t = np.clip((q*dx + r*dy)/norm, 0., 1.)
            np.minimum(best, (q-dx*t)**2 + (r-dy*t)**2, out=best)
        hits[i, ids] = best + dz2[ids] < .195**2
    return hits


def _scan(d, rays, pose, paths, origin, lo, hi):
    """One frame at a time. Cull the union box before testing individual paths."""
    # The upper bound on axial depth uses the exact linear inverse, including
    # the slight deviations from orthogonality allowed by the pose contract.
    eye, rot = pose[:3, 3], pose[:3, :3]
    z = np.linalg.inv(rot)[2]
    far = np.maximum((lo-eye)*z, (hi-eye)*z).sum()
    pix = np.flatnonzero((d > 0.) & (d <= far))
    xyz = (rays[pix]*d[pix, None]) @ rot.T + eye
    xyz_in = ((xyz >= lo) & (xyz <= hi)).all(1)
    pix, xyz = pix[xyz_in], xyz[xyz_in]
    x, y, h = (xyz-origin).T
    outside_start = x*x + y*y + np.maximum(abs(h)-.30, 0.)**2 > .205**2
    pix, xyz = pix[outside_start], xyz[outside_start]
    hits = _intersections(xyz, paths, origin)
    used = hits.any(0)
    return pix[used], xyz[used], hits[:, used]


def _revisit(old, pose, k, d, rays, lookup, near):
    """Fixed old coordinates, nearest integer pixel. No nearest-sparse-ray fill.

    A matched centre needs a second candidate-specific sweep test. A more
    distant centre cannot establish DEEPER without a complete dense footprint.
    """
    eye, rot = pose[:3, 3], pose[:3, :3]
    q = (old-eye) @ np.linalg.inv(rot).T
    state = np.full(len(old), OUTSIDE, dtype=np.int8)
    state[(q[:, 2] > 0.) & (q[:, 2] <= .05)] = INCOMPLETE
    address = np.full(len(old), -1, dtype=np.int32)
    front = np.flatnonzero(q[:, 2] > .05)
    local = q[front]
    u, v = np.rint(local[:, :2]/local[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2]).T
    h, w = d.shape if lookup is None else lookup.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    j = front[inside]
    u, v = u[inside].astype(int), v[inside].astype(int)
    pix = v*w+u if lookup is None else lookup[v, u]
    state[j] = INCOMPLETE
    j, pix = j[pix >= 0], pix[pix >= 0]
    depth = d.ravel()[pix].astype(float)
    valid = depth > 0.
    j, pix, depth = j[valid], pix[valid], depth[valid]
    address[j] = pix
    z = q[j, 2]
    fresh = (rays[pix]*depth[:, None]) @ rot.T + eye
    same = np.linalg.norm(fresh-old[j], axis=1) <= .010
    if near is not None:
        state[j[near[pix] > 0]] = AMBIGUOUS
        state[j[near[pix] > z+.16]] = DEEPER
    state[j[depth < z-.010]] = OCCLUDED
    state[j[same]] = SUPPORT
    return state, address


def _empty(reason=None, grid=False):
    n = 0 if reason is None else None
    return dict(unsupported=reason, current=n, history=n,
                grid_current=n if grid else None, grid_history=n if grid else None,
                states=dict.fromkeys(STATES, n), first={})


def audit(x, up_cv, protocol):
    """One JSON row per native proposal, for a verified RGB-free intake archive.

    The grid counts use the exact V3 rays and optical range, before any
    domain, lifetime, voxel or capacity filtering. They are absent for
    sparse depth_uv or resolutions without a V3 grid.
    Coordinates in first are in the first-camera horizontal frame of V3.
    """
    v3._check(x, protocol, archived=True)
    k = x['K_rgb'].astype(float)
    try:
        poses, plans = v3.horizontal(x, up_cv)
        if k[0, 1] != 0 or k[1, 0] != 0:
            raise v3.Unsupported('camera_skew')
    except v3.Unsupported as exc:
        return [_empty(str(exc)) for _ in x['request_cv']]
    origin = poses[-1, :3, 3]
    uv, rays, lookup, grid = _sensor(x)
    rows, active, paths = [], [], []
    for p in plans:
        if abs(p[:, 2]-origin[2]).max() > v3.HEIGHT_TOL:
            rows.append(_empty('nonhorizontal_path'))
            continue
        row = _empty(grid=grid is not None)
        rows.append(row)
        if not np.any(np.diff(p[:, :2], axis=0)):
            continue
        active.append(row)
        # _check proves every dynamic node is the specified linear interpolation.
        paths.append(p[[0, -1], :2] if protocol in ('counterfactual', 'diverse') else p[:, :2])
    if not active:
        return rows

    xy = np.concatenate(paths)
    lo = np.r_[xy.min(0)-.20, origin[2]-.50]
    hi = np.r_[xy.max(0)+.20, origin[2]+.50]
    depth = x['depth_m']
    last = len(depth)-1
    near = _neighbour_min(depth[last]) if lookup is None else None
    current = np.zeros((len(paths), len(uv)), dtype=bool)
    for tick in (last, *range(last)):
        d = depth[tick].ravel()
        pix, xyz, hits = _scan(d, rays, poses[tick], paths, origin, lo, hi)
        if not len(pix):
            continue
        if tick == last:
            current[:, pix] = hits
        else:
            state, address = _revisit(xyz, poses[last], k, depth[last], rays, lookup, near)
        if grid is not None:
            sampled = grid[pix] & (d[pix] > .05) & (d[pix] < 100.)
        key = 'current' if tick == last else 'history'
        for a, row in enumerate(active):
            j = np.flatnonzero(hits[a])
            if not len(j):
                continue
            row[key] += len(j)

            def example(i, status):
                return dict(tick=tick, native_uv=uv[pix[i]].tolist(), depth_m=float(d[pix[i]]),
                            xyz=xyz[i].tolist(), state=status)

            if tick == last:
                row['first']['current'] = example(j[0], 'current')
            else:
                codes = state[j]
                matched = np.flatnonzero(codes == SUPPORT)
                lost = ~current[a, address[j[matched]]]
                codes[matched[lost]] = LOST_SWEEP
                for code, count in enumerate(np.bincount(codes, minlength=len(STATES))):
                    status = STATES[code]
                    row['states'][status] += int(count)
                    if count and status not in row['first']:
                        row['first'][status] = example(j[np.argmax(codes == code)], status)
            if grid is not None:
                name = 'grid_'+key
                taken = sampled[j]
                row[name] += int(taken.sum())
                if taken.any() and name not in row['first']:
                    b = np.argmax(taken)
                    status = 'current' if tick == last else STATES[codes[b]]
                    row['first'][name] = example(j[b], status)

    for row in active:
        require(sum(row['states'].values()) == row['history']
                and (not row['states']['support'] or row['current']), 'witness partition')
        if grid is not None:
            require(row['grid_current'] <= row['current'] and row['grid_history'] <= row['history'],
                    'grid witness subset')
    return rows
