"""Attribute frozen C9-A overlaps and retrospective HY tiles to observed tracks.

A source is a chain of associated depth components, not an object identity.
Sites are measured foreground pixels only. Track fits use the final second,
but sites include every linked anchor across the observed two seconds.
"""
from collections import defaultdict, deque

import numpy as np

from . import geometry as g


KINEMATICS = (
    'linear_x0_m', 'linear_z0_m', 'linear_vx_mps', 'linear_vz_mps', 'linear_rmse_m',
    'quad_x0_m', 'quad_z0_m', 'quad_vx_mps', 'quad_vz_mps',
    'quad_ax_mps2', 'quad_az_mps2', 'quad_rmse_m',
    'radius_m', 'radius_mad_m', 'fit_span_s', 'fit_count',
    'last_age_s', 'track_span_s', 'track_count', 'max_fit_gap_s',
)


def _fit(track, ego, tau):
    # Identical selection, time ordering and least squares to geometry._predict.
    rows = [obs for obs in track if obs[0] >= -1.]
    if len(rows) < 6 or rows[0][0] - rows[-1][0] < .50:
        return None
    ts, xy, radius = map(np.asarray, zip(*rows))
    r = np.median(radius)
    terms, scores = [], []
    for degree in (1, 2):
        design = np.vander(ts, degree+1, increasing=True)
        coeff = np.linalg.lstsq(design, xy, rcond=None)[0]
        pred = np.vander(tau, degree+1, increasing=True) @ coeff
        gap = np.linalg.norm(ego-pred[None], axis=2).min(axis=1) - (.20+r)
        scores.append(-gap)
        terms.extend(coeff[:2].ravel())
        if degree == 2:
            terms.extend(2*coeff[2])
        terms.append(np.sqrt(np.mean(np.sum((xy-design @ coeff)**2, axis=1))))
    terms.extend((r, np.median(np.abs(radius-r)), ts[0]-ts[-1], len(rows),
                  -ts[0], ts[0]-track[-1][0], len(track), np.max(-np.diff(ts))))
    return scores, terms


def _components(counts):
    # Recover the exact cell memberships discarded by geometry._clusters.
    # Keep both component order and DFS summation order for centroid matching.
    live = set(np.flatnonzero(counts >= 8).tolist())
    nx = g._NX
    while live:
        todo = [min(live)]
        live.remove(todo[0])
        cells = []
        while todo:
            i = todo.pop()
            cells.append(i)
            for step in (-nx-1, -nx, 1-nx, -1, 1, nx-1, nx, nx+1):
                j = i+step
                if j in live and abs(i % nx - j % nx) <= 1:
                    live.remove(j)
                    todo.append(j)
        if counts[cells].sum() >= 32:
            yield cells


def _owners(counts, links):
    # For equal centres/radii the original sorted (distance, track, blob)
    # assignment consumes identical blobs in order of track creation. Include
    # ineligible tracks in the queue so no pixels leak to the next track.
    owners = np.full(g._SIZE, -1, dtype=int)
    for cells, (center, radius) in zip(_components(counts), g._clusters(counts), strict=True):
        loc = np.column_stack((g._GX[cells], g._GZ[cells]))
        if not np.array_equal(center, loc.mean(axis=0)):
            raise ValueError('C9-A cell assignment drift')
        q = links.get((*center, radius))
        if q:
            owners[cells] = q.popleft()
    if any(links.values()):
        raise ValueError('unmatched C9-A source')
    return owners


def _sites(i, depth, poses, k, anchors, owners, slot, counts):
    # Reproject at native pixel resolution on the 13 anchors only. Mark only
    # pixels individually contradicted by observed free space within a cell.
    d, p = depth[i].astype(np.float64, copy=False), poses[i]
    xn = (np.arange(624)-k[0, 2])/k[0, 0]
    yn = (np.arange(360)-k[1, 2])/k[1, 1]
    dx, dy = d*xn[None], d*yn[:, None]
    y = p[1, 0]*dx + p[1, 1]*dy + p[1, 2]*d + p[1, 3]
    v, u = np.nonzero((d > 0) & (np.abs(y) <= .50))
    a, b, c = dx[v, u], dy[v, u], d[v, u]
    x = p[0, 0]*a + p[0, 1]*b + p[0, 2]*c + p[0, 3]
    z = p[2, 0]*a + p[2, 1]*b + p[2, 2]*c + p[2, 3]
    ix, iz = np.floor((x+2.5)/g._CELL).astype(int), np.floor(z/g._CELL).astype(int)
    ok = (ix >= 0) & (ix < g._NX) & (iz >= 0) & (iz < g._NZ)
    idx = iz[ok]*g._NX + ix[ok]
    kept = owners[idx] >= 0
    ids = np.flatnonzero(ok)[kept]
    active = g._motion(i, anchors, x[ids], y[v[ids], u[ids]], z[ids], k)
    cells = idx[kept][active]
    if not np.array_equal(np.bincount(cells, minlength=g._SIZE),
                          np.where(owners >= 0, counts, 0)):
        raise ValueError('C9-A source pixel count drift')
    ids = ids[active]
    tile = (v[ids]//12)*52 + u[ids]//12
    slot[:] = np.bincount(owners[cells]*1560+tile, minlength=slot.size).reshape(slot.shape)


def aggregate(data):
    """Return per-action maxima. Empty track sets produce only missing scores."""
    return {name: np.fmax.reduce(data[name], axis=0, initial=np.nan)
            for name in ('velocity', 'accel')}


def features(depth_m, camera_cv, K_rgb, t_s, actions_m):
    """Return raw, unpadded track arrays. Use only at query time.

    sites[T,13,30,52] is int32. velocity[T,A] and accel[T,A] are signed
    overlap estimates in metres, kinematics[T,20] follows KINEMATICS.
    T can be zero. A zero slot means no assigned observed foreground pixels.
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
    _, motion, _, all_sites = g._maps(d, poses, k)
    times = ts-ts[-1]
    tau = np.linspace(0., 1., 121)
    ego = a[:, None, [0, 2]] * tau[None, :, None]
    frames = {times[i]: i for i in range(0, 49, 4)}
    links = {i: defaultdict(deque) for i in frames.values()}
    scores, stats = [], []
    for track in g._tracks(motion, times):
        fit = _fit(track, ego, tau)
        owner = -1
        if fit is not None:
            owner = len(scores)
            scores.append(fit[0])
            stats.append(fit[1])
        for t, center, radius in track:
            if t in frames:
                links[frames[t]][(*center, radius)].append(owner)
    n = len(scores)
    overlaps = np.asarray(scores, dtype=np.float64).reshape(n, 2, len(a))
    sites = np.zeros((n, 13, 30, 52), dtype=np.int32)
    result = dict(velocity=overlaps[:, 0], accel=overlaps[:, 1], sites=sites,
                  kinematics=np.asarray(stats, dtype=np.float64).reshape(n, len(KINEMATICS)))
    if not np.isfinite(overlaps).all() or not np.isfinite(result['kinematics']).all():
        raise ValueError('nonfinite track fit')
    original = g._predict(motion, times, a)
    reduced = aggregate(result)
    for name, expected in zip(('velocity', 'accel'), original):
        if not np.array_equal(reduced[name], expected, equal_nan=True):
            raise ValueError('C9-A score drift '+name)
    if n:
        anchors = g._anchors(d, poses, (0, 24, 48))
        for i, at_frame in links.items():
            owners = _owners(motion[i], at_frame)
            if (owners >= 0).any():
                _sites(i, d, poses, k, anchors, owners, sites[:, i//4], motion[i])
    if (sites.sum(axis=0) > all_sites).any():
        raise ValueError('duplicate foreground ownership')
    return result
