"""Observed-depth controls for the T1 counterfactual histories only.

Treat points contradicted by visible free space as possible motion. This does
not establish object identity, a current collision or the safety of a route.
The returned scores are signed predicted overlaps in metres, not probabilities.
"""
import numpy as np


# X right, Y down, Z forward in the query camera. Spatial cells are for
# aggregation; all measured pixels are backprojected at native resolution.
_CELL = .05
_NX, _NZ = 100, 70
_SIZE = _NX * _NZ
_Z, _X = np.indices((_NZ, _NX))
_GX = (_X.ravel() + .5) * _CELL - 2.5
_GZ = (_Z.ravel() + .5) * _CELL


def _anchors(depth, poses, ids):
    # A discontinuity or invalid return in a 3x3 footprint cannot certify
    # empty space. Use the depth minimum to reduce edge reprojection errors.
    refs = []
    for i in ids:
        d = depth[i]
        near = np.zeros_like(d)
        m = np.minimum(np.minimum(d[:, :-2], d[:, 1:-1]), d[:, 2:])
        near[1:-1, 1:-1] = np.minimum(np.minimum(m[:-2], m[1:-1]), m[2:])
        refs.append((i, np.linalg.inv(poses[i]), near))
    return refs


def _motion(i, anchors, x, y, z, k):
    moving = np.zeros(len(z), dtype=bool)
    for j, b, d in anchors:
        if i == j:
            continue
        zr = b[2, 0]*x + b[2, 1]*y + b[2, 2]*z + b[2, 3]
        fx = np.zeros_like(zr)
        np.divide(1., zr, out=fx, where=zr > .05)
        u = np.rint(k[0, 2]+k[0, 0]*(b[0, 0]*x+b[0, 1]*y+b[0, 2]*z+b[0, 3])*fx)
        v = np.rint(k[1, 2]+k[1, 1]*(b[1, 0]*x+b[1, 1]*y+b[1, 2]*z+b[1, 3])*fx)
        valid = (zr > .05) & (u >= 0) & (u < 624) & (v >= 0) & (v < 360)
        moving[valid] |= d[v[valid].astype(int), u[valid].astype(int)] > zr[valid]+.16
    return moving


def _maps(depth, poses, k):
    full = _anchors(depth, poses, (0, 24, 48))
    short = _anchors(depth, poses, (36, 42, 48))
    surface = np.zeros((49, _SIZE), dtype=np.int32)
    motion = np.zeros_like(surface)
    recent = np.zeros((13, _SIZE), dtype=np.int32)
    sites = np.zeros((13, 30, 52), dtype=np.int32)
    xn = (np.arange(624)-k[0, 2])/k[0, 0]
    yn = (np.arange(360)-k[1, 2])/k[1, 1]
    for i, (d, p) in enumerate(zip(depth, poses)):
        d = d.astype(np.float64, copy=False)
        dx, dy = d*xn[None], d*yn[:, None]
        # Keep the vertical reach of the query capsule, including its caps.
        y = p[1, 0]*dx + p[1, 1]*dy + p[1, 2]*d + p[1, 3]
        v, u = np.nonzero((d > 0) & (np.abs(y) <= .50))
        a, b, c = dx[v, u], dy[v, u], d[v, u]
        x = p[0, 0]*a + p[0, 1]*b + p[0, 2]*c + p[0, 3]
        z = p[2, 0]*a + p[2, 1]*b + p[2, 2]*c + p[2, 3]
        ix, iz = np.floor((x+2.5)/_CELL).astype(int), np.floor(z/_CELL).astype(int)
        ok = (ix >= 0) & (ix < _NX) & (iz >= 0) & (iz < _NZ)
        idx = iz[ok]*_NX + ix[ok]
        xyz = x[ok], y[v, u][ok], z[ok]
        active = _motion(i, full, *xyz, k)
        surface[i] = np.bincount(idx, minlength=_SIZE)
        motion[i] = np.bincount(idx[active], minlength=_SIZE)
        if i % 4 == 0:
            tile = (v[ok][active]//12)*52 + u[ok][active]//12
            sites[i//4] = np.bincount(tile, minlength=30*52).reshape(30, 52)
        if i >= 36:
            active_short = _motion(i, short, *xyz, k)
            recent[i-36] = np.bincount(idx[active_short], minlength=_SIZE)
    return surface, motion, recent, sites


def _clusters(counts):
    """8-connected foreground, adjacent 5 cm cells, no object labels."""
    live = set(np.flatnonzero(counts >= 8).tolist())
    blobs = []
    while live:
        todo = [min(live)]
        live.remove(todo[0])
        cells = []
        while todo:
            i = todo.pop()
            cells.append(i)
            for step in (-_NX-1, -_NX, 1-_NX, -1, 1, _NX-1, _NX, _NX+1):
                j = i+step
                if j in live and abs(i % _NX - j % _NX) <= 1:
                    live.remove(j)
                    todo.append(j)
        if counts[cells].sum() < 32:
            continue
        loc = np.column_stack((_GX[cells], _GZ[cells]))
        center = loc.mean(axis=0)
        radial = np.linalg.norm(loc-center, axis=1)
        radius = np.percentile(radial, 90) + _CELL/2
        blobs.append((center, radius))
    return blobs


def _tracks(motion, times):
    """Backward nearest-neighbour association, one-to-one within each frame."""
    tracks = []
    for t, counts in zip(times[::-1], motion[::-1]):
        blobs = _clusters(counts)
        cost = []
        for i, chain in enumerate(tracks):
            last, loc, _ = chain[-1]
            dt = last-t
            if dt <= .25:
                for j, (center, _) in enumerate(blobs):
                    dist = np.linalg.norm(loc-center)
                    if dist <= .15 + 1.6*dt:
                        cost.append((dist, i, j))
        used, taken = set(), set()
        for _, i, j in sorted(cost):
            if i not in used and j not in taken:
                tracks[i].append((t, *blobs[j]))
                used.add(i)
                taken.add(j)
        if t >= -.25:
            for j, blob in enumerate(blobs):
                if j not in taken:
                    tracks.append([(t, *blob)])
    return tracks


def _predict(motion, times, actions):
    # Fit both hypotheses on the same observed support during the last second.
    # Gaps and short tracks stay missing, never replaced by static evidence.
    scores = np.full((2, len(actions)), np.nan)
    tau = np.linspace(0., 1., 121)
    ego = actions[:, None, [0, 2]] * tau[None, :, None]
    for track in _tracks(motion, times):
        rows = [obs for obs in track if obs[0] >= -1.]
        if len(rows) < 6 or rows[0][0] - rows[-1][0] < .50:
            continue
        ts, xy, radius = map(np.asarray, zip(*rows))
        r = np.median(radius)
        for i in (0, 1):
            coeff = np.linalg.lstsq(np.vander(ts, 2+i, increasing=True), xy, rcond=None)[0]
            pred = np.vander(tau, 2+i, increasing=True) @ coeff
            gap = np.linalg.norm(ego-pred[None], axis=2).min(axis=1) - (.20+r)
            scores[i] = np.fmax(scores[i], -gap)
    return scores


def _hist(surface, motion):
    # Four disjoint temporal groups. Time order, units and pixel mass preserved.
    return np.vstack([p.mean(axis=0) for data in (surface, motion)
                      for p in np.array_split(data, 4)])


def _read(hist, actions):
    """Action coordinates: forward distance in thirds, signed lateral metres."""
    rows = []
    for x, _, z in actions:
        theta = np.arctan2(x, z) if x or z else 0.
        s, c, length = np.sin(theta), np.cos(theta), np.hypot(x, z)
        u, v = s*_GX + c*_GZ, c*_GX - s*_GZ
        along = np.searchsorted([0., length/3, length*2/3, length], u, side='right')
        across = np.searchsorted([-.50, -.20, .20, .50], v, side='right')
        idx = along*5 + across
        rows.append(np.concatenate([np.bincount(idx, weights=w, minlength=25) for w in hist]))
    return np.log1p(np.asarray(rows))


def features(depth_m, camera_cv, K_rgb, t_s, actions_m):
    """Read one 2 s history, arbitrarily ordered plans, never branch metadata.

    The global vector uses a fixed 1 m forward grid independently of all plans.
    Sites count candidate pixels at the 13 HY temporal anchor frames 0,4,...48.
    A site uses retrospective history and may not be used for online writes.
    """
    d = np.asarray(depth_m)
    poses, k, ts, a = [np.asarray(x, dtype=np.float64)
                       for x in (camera_cv, K_rgb, t_s, actions_m)]
    if (d.shape != (49, 360, 624) or poses.shape != (49, 4, 4) or k.shape != (3, 3)
            or ts.shape != (49,) or a.ndim != 2 or a.shape[1] != 3 or not len(a)
            or not all(np.isfinite(x).all() for x in (d, poses, k, ts, a))
            or d.min() < 0 or k[0, 0] <= 0 or k[1, 1] <= 0 or (a[:, 1] != 0).any()
            or not np.allclose(ts, np.arange(49)/24, atol=1e-6, rtol=0)
            or not np.allclose(poses[-1], np.eye(4), atol=1e-5)):
        raise ValueError('invalid T1 history, intrinsics, clock or candidate')
    surface, motion, short, sites = _maps(d, poses, k)
    vel, acc = _predict(motion, ts-ts[-1], a)
    hist = _hist(surface, motion)
    return dict(velocity=vel, accel=acc, sites=sites, local=_read(hist, a),
                last=_read(surface[-1:], a),
                recent=_read(_hist(surface[-13:], short), a),
                wrong=_read(hist, a*[-1., 1., 1.]),
                **{'global': _read(hist, np.array([[0., 0., 1.]]))[0]})
