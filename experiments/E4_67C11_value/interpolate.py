"""C11-B7. Test paired nominations with horizontal and quantized velocities.

Only endpoint measurements can lock a velocity. The midpoint is a separate
challenge. Agreement cannot establish object identity or certify an action.
"""
import numpy as np

from wms.safemove import require
from . import motion_votes as votes
from .paired_check import ANCHORS, LAG, NEIGHBOURS, _calibration, _project, _read, _xyz
from .ray import HEIGHT, VELOCITIES, WIDTH


PER_SLOT = 1 + 9 + 1 + 1 + 3 + 1 + 2
BUDGET = len(ANCHORS) * PER_SLOT
GRID = np.asarray(VELOCITIES)
NONZERO = np.flatnonzero(GRID.any(axis=1))


def sweep(x0, velocity, valid, actions_m):
    """B0 capsule sweep for a separate horizontal velocity at each [slot, arm]."""
    a = np.asarray(actions_m, dtype=np.float64)
    require(a.shape == (34, 3) and np.isfinite(a).all() and not a[:, 1].any(),
            'B7 horizontal candidate bank')
    x0, velocity = (np.asarray(v, dtype=np.float64) for v in (x0, velocity))
    valid = np.asarray(valid)
    require(valid.ndim == 2 and valid.dtype == bool
            and x0.shape == velocity.shape == (*valid.shape, 3)
            and np.isfinite(x0).all() and np.isfinite(velocity).all()
            and not velocity[..., 1].any(), 'B7 sweep inputs')
    x, y, z = np.moveaxis(x0, -1, 0)
    cap2 = np.maximum(np.abs(y)-.30, 0.)**2
    eligible = valid & (x*x + z*z + cap2 > .205**2) & (cap2 < .195**2)
    dx, _, dz = np.moveaxis(a[:, None, None] - velocity, -1, 0)
    norm2 = dx*dx + dz*dz
    tau = np.divide(x*dx + z*dz, norm2, where=norm2 > 0., out=np.zeros_like(norm2))
    tau = np.clip(tau, 0., 1.)
    hit = (x-dx*tau)**2 + (z-dz*tau)**2 + cap2 < .195**2
    return hit & eligible & a.any(axis=1)[:, None, None]


def _measure(k, pose, depth_m, tick, predicted, enabled):
    """Read only projected centres. Retain duplicate charges and missing depths."""
    row, col, z = _project(k, pose, tick, predicted, enabled.any(axis=1))
    row[~enabled] = col[~enabled] = -1
    z[~enabled] = 0.
    i, j = np.nonzero(row >= 0)
    depth = np.zeros_like(z)
    depth[i, j] = _read(depth_m, tick[i], row[i, j], col[i, j])
    measured = _xyz(k, pose, tick[:, None], row, col, depth)
    distance = np.where(depth > 0., np.linalg.norm(measured-predicted, axis=-1), 0.)
    return row, col, z, depth, measured, distance


def _static_patch(k, pose, depth_m, u, xyz, valid):
    """Keep the B5 centre read at edges. Only a complete patch can be deeper."""
    row, col, z = _project(k, pose, u, xyz[:, None], valid)
    row, col, z = row[:, 0], col[:, 0], z[:, 0]
    visible = (row >= 1) & (row < HEIGHT-1) & (col >= 1) & (col < WIDTH-1)
    patch = np.zeros((len(u), 9))
    centre = row >= 0
    patch[centre, 0] = _read(depth_m, u[centre], row[centre], col[centre])
    dy, dx = np.asarray(NEIGHBOURS).T
    patch[visible, 1:] = _read(depth_m, u[visible, None], row[visible, None]+dy,
                               col[visible, None]+dx)
    near = patch.min(axis=1)
    observed = visible & (near > 0.)
    return dict(static_row=row, static_col=col, static_z=z, patch=patch, visible=visible,
                observed=observed, deeper=observed & (near > z+.16))


def _nearest(velocity):
    # NONZERO is in B0 order. argmin resolves exact ties at the lowest index.
    delta = velocity[:, None] - GRID[NONZERO]
    return NONZERO[np.argmin(np.sum(delta**2, axis=-1), axis=1)]


def verify(later, earlier, K_rgb, camera_cv, t_s, depth_m, actions_m):
    """Check eight pairs of global addresses at t and u=t-12, in input order.

    The two arms are continuous and nearest nonzero grid speed. Midpoint arrays
    are [slot, arm, positive/reverse/static]. Distances are meaningful only
    where available. The static midpoint is read once for either or both arms.
    Both sweeps depend on the locked endpoints alone, before any midpoint test.
    """
    k, pose, time = _calibration(K_rgb, camera_cv, t_s)
    require(depth_m.shape == (49, HEIGHT, WIDTH), 'B7 depth shape')
    later, tick, y, x = votes._addresses(later)
    earlier, u, uy, ux = votes._addresses(earlier)
    require(np.array_equal(np.sort(tick), ANCHORS) and np.array_equal(u, tick-LAG),
            'B7 one paired nomination per anchor')
    anchor_depth = _read(depth_m, tick, y, x)
    xyz = _xyz(k, pose, tick, y, x, anchor_depth)
    valid = anchor_depth > 0.
    static = _static_patch(k, pose, depth_m, u, xyz, valid)
    early_depth = _read(depth_m, u, uy, ux)
    early_xyz = _xyz(k, pose, u, uy, ux, early_depth)
    pair_valid = valid & (early_depth > 0.)

    # Use the earlier nomination only for its horizontal location. Re-measure
    # at the anchor's height in the query coordinate system, also on grid.
    q_u = early_xyz.copy()
    q_u[:, 1] = xyz[:, 1]
    q_u[~pair_valid] = 0.
    continuous = (xyz-q_u) / .5
    continuous[~pair_valid] = 0.
    zero_speed = pair_valid & ~continuous.any(axis=1)
    grid_index = _nearest(continuous)
    velocity = np.stack((continuous, GRID[grid_index]), axis=1)
    velocity[~pair_valid] = 0.
    grid_index[~pair_valid] = -1
    predicted = np.stack((q_u, xyz-.5*velocity[:, 1]), axis=1)
    enabled = np.broadcast_to(pair_valid[:, None], predicted.shape[:2])
    er, ec, ez, ed, measured, error = _measure(k, pose, depth_m, u, predicted, enabled)
    early_same = (er == uy[:, None]) & (ec == ux[:, None])
    quant_same = (er[:, 0] >= 0) & (er[:, 0] == er[:, 1]) & (ec[:, 0] == ec[:, 1])
    height_gap = np.where(pair_valid, np.abs(early_xyz[:, 1]-xyz[:, 1]), 0.)
    endpoint_available = ed > 0.
    locked = (static['deeper'] & ~zero_speed)[:, None] & endpoint_available & (error <= .010)
    first = xyz[:, None] + (time[-1]-time[tick])[:, None, None]*velocity
    second = measured + (time[-1]-time[u])[:, None, None]*velocity
    both = sweep(first, velocity, locked, actions_m) & sweep(second, velocity, locked, actions_m)

    # Four signed probes and one common static probe, without pooling the arms.
    mid = tick - LAG//2
    signed = np.stack((velocity, -velocity), axis=2).reshape(len(tick), 4, 3)
    centres = np.concatenate((xyz[:, None]-.25*signed, xyz[:, None]), axis=1)
    select = np.column_stack((np.repeat(locked, 2, axis=1), locked.any(axis=1)))
    mr, mc, mz, md, _, dist = _measure(k, pose, depth_m, mid, centres, select)
    slots = [[0, 1, 4], [2, 3, 4]]
    row = np.where(locked[..., None], mr[:, slots], -1)
    col = np.where(locked[..., None], mc[:, slots], -1)
    z, depth, distance = (np.where(locked[..., None], a[:, slots], 0.) for a in (mz, md, dist))
    available = depth > 0.
    accepted = available & (distance <= .010)

    reads_slot = (2 + (static['static_row'] >= 0) + 8*static['visible']
                  + (er >= 0).sum(axis=1) + (mr >= 0).sum(axis=1))
    require((reads_slot <= PER_SLOT).all(), 'B7 depth read budget')
    return dict(later=later, earlier=earlier, tick=tick, u=u, midpoint=mid, xyz=xyz,
                anchor_depth=anchor_depth, valid=valid, early_depth=early_depth,
                early_xyz=early_xyz, pair_valid=pair_valid, zero_speed=zero_speed,
                q_u=q_u, grid_index=grid_index, velocity=velocity, **static,
                early_same=early_same, quant_same=quant_same, height_gap=height_gap,
                endpoint_row=er, endpoint_col=ec, endpoint_z=ez, endpoint_depth=ed,
                endpoint_measured=measured, endpoint_available=endpoint_available,
                endpoint_distance=error, locked=locked, both=both, row=row, col=col,
                z=z, depth=depth, available=available, distance=distance, accepted=accepted,
                reads_slot=reads_slot, reads=np.asarray(reads_slot.sum()),
                budget=np.asarray(BUDGET))
