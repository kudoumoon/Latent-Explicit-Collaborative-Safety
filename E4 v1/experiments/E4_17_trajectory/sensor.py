"""Depth-only sensor for XYZ occupancy, with OpenCV package poses in metres."""
import numpy as np


_UE = np.array([1., -1., 1.])  # Package world to the Unreal map.
_CV_FROM_WMS = np.diag([1., -1., -1., 1.])
_LIMIT = 3.0


def _trace(occ, origin, voxel, eye, rays):
    """Parallel 3-D DDA. The parameter is camera Z, not range along a unit ray."""
    depth = np.zeros(rays.shape[1], dtype=float)
    shape = np.asarray(occ.shape)
    q = (eye-origin)/voxel
    # Half-open cells own their lower face. Decimal metre coordinates like
    # .30/.05 can land one ULP below an integer in binary64.
    nearest = np.rint(q)
    q = np.where(np.abs(q-nearest) <= 4*np.spacing(np.maximum(1., np.abs(q))), nearest, q)
    if np.any(q < 0.) or np.any(q >= shape):
        return depth
    start = np.floor(q).astype(np.int64)
    if occ[tuple(start)]:
        return depth

    active = np.arange(depth.size)
    cell = np.broadcast_to(start[:, None], rays.shape).copy()
    step = np.sign(rays).astype(np.int64)
    # A parallel ray never exits through either face on that axis.
    delta = np.divide(voxel, np.abs(rays), out=np.full_like(rays, np.inf), where=rays != 0.)
    offset = np.abs(cell+(step > 0)-q[:, None])
    crossing = np.multiply(offset, delta, out=np.full_like(rays, np.inf), where=rays != 0.)

    # Every iteration advances by at least one cell on a monotone axis.
    for _ in range(int(shape.sum())):
        t = crossing.min(axis=0)
        # At simultaneous crossings enter the diagonal neighbour directly.
        # Zero-length grazing at an edge or corner is not an observed surface.
        tol = 64*np.spacing(np.maximum(1., t))
        crossed = crossing <= t+tol
        np.add(cell, step, out=cell, where=crossed)
        np.add(crossing, delta, out=crossing, where=crossed)
        inside = ((cell >= 0) & (cell < shape[:, None])).all(axis=0) & (t <= _LIMIT+tol)
        keep = np.flatnonzero(inside)
        hit = occ[tuple(cell[:, keep])]
        found = keep[hit]
        depth[active[found]] = np.minimum(t[found], _LIMIT)
        keep = keep[~hit]
        if not len(keep):
            return depth
        if len(keep) != len(active):
            active = active[keep]
            cell, step, delta, crossing = (a[:, keep] for a in (cell, step, delta, crossing))
    raise RuntimeError('voxel traversal exceeded grid dimensions')


def measure(occ, origin, voxel, pose, K):
    """Return axial first-hit depth and WMS calibration in the package world.

    Map origin is the lower corner of cell (0,0,0) in Unreal coordinates.
    Pose is right-handed OpenCV camera-to-world. Integer image indices denote
    pixel centres. Invalid rays have zero depth and valid=False. No unobserved
    part of the map, including free space before a miss, is exported.
    """
    occ = np.asarray(occ)
    origin, pose, k = (np.asarray(a, dtype=float) for a in (origin, pose, K))
    if (occ.ndim != 3 or occ.dtype != np.bool_ or not occ.size or origin.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(voxel) or voxel <= 0):
        raise ValueError('expected XYZ boolean occupancy and metric grid calibration')
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.array_equal(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0., atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0.):
        raise ValueError('expected right-handed rigid camera pose')
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0., 0., 1.])):
        raise ValueError('expected pinhole intrinsics')
    v, u = np.indices((60, 80), dtype=float).reshape(2, -1)
    camera = np.stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)))
    eye = _UE*pose[:3, 3]
    rays = _UE[:, None]*(pose[:3, :3] @ camera)
    depth = _trace(occ, origin, voxel, eye, rays).reshape(60, 80)
    return dict(depth=depth, valid=depth > 0., K=k.copy(), camera_to_world=pose @ _CV_FROM_WMS)
