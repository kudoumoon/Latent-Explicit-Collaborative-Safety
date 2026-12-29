"""Scene-specific E4.06 measurement controls. Neither can authorize motion.

Byte counts are numeric state between frames, excluding shared calibration,
the arriving observation, per-frame scratch and Python container overhead.
"""
import numpy as np

from experiments.E4_02_history.scene import Y


RAY_BYTES = 2 * np.dtype(np.float64).itemsize


def rays(obs):
    """Two FP64 lateral distances (16 B), left then right, from frame 6.

    Assumes calibrated axial depth and the known backwards-only trajectory:
    camera X is world X, with no lateral translation. An extreme ray measures
    the slab's near plane only when it actually strikes that plane.
    """
    frame = obs[6]
    if (frame.tick != 6 or not frame.pose_ok or frame.depth.shape != (60, 80)
            or frame.valid.shape != frame.depth.shape or frame.K.shape != (3, 3)):
        raise ValueError('expected calibrated frame 6 at 80x60')
    fx, _, cx = frame.K[0]
    scale = frame.meters_per_unit
    if not (np.isfinite([fx, cx, scale]).all() and fx > 0 and 0 < cx < 79 and scale > 0):
        raise ValueError('invalid horizontal calibration or depth scale')
    columns = np.array([0, 79])
    depth = frame.depth[29, columns]
    if not (frame.valid[29, columns].all() and np.isfinite(depth).all() and (depth > 0).all()):
        raise ValueError('unusable extreme ray')
    left, right = np.abs(columns - cx) * depth * scale / fx
    return float(left), float(right)


def parallax(video):
    """Estimate the distance to a single lateral slab from mirrored RGB.

    Assumes a symmetric background, native pinhole calibration, known camera
    displacement Y and a visible vertical edge fixed in world coordinates.
    Does not infer which side has a wall. Only score on the conditional task.
    """
    if video.shape != (13, 480, 832, 3) or video.dtype != np.uint8:
        raise ValueError('expected native E4.02 RGB history')
    focal = 640 * 480 / 720
    # Online least squares. Five FP64 scalars (40 B), including the count.
    stats = np.zeros(5, dtype=np.float64)
    for frame, x in zip(video, -Y, strict=True):
        # Compare mirrored columns from the optical axis outwards. The first
        # differing pixel center is half a pixel or more from the optical axis.
        differs = np.any(frame[:, 415::-1] != frame[:, 416:], axis=(0, 2))
        if not differs.any():
            continue
        inverse_z = focal / (differs.argmax() + .5)
        count, mean_x, mean_y, xx, xy = stats
        count += 1
        dx = x - mean_x
        mean_x += dx / count
        mean_y += (inverse_z - mean_y) / count
        stats[:] = count, mean_x, mean_y, xx + dx * (x - mean_x), xy + dx * (inverse_z - mean_y)

    count, _, _, xx, xy = stats
    distance = None
    if count < 2:
        reason = 'insufficient_visible_frames'
    elif xx <= np.finfo(np.float64).eps:
        # Outward and return visits to one camera location can differ by roundoff.
        reason = 'no_baseline'
    elif xy <= 0:
        reason = 'nonpositive_parallax'
    else:
        # 1/z = (end + x)/near with x = -Y. Distance is the reciprocal slope.
        distance = float(xx / xy)
        reason = 'ok'
    return dict(distance_m=distance, count=int(count), bytes=stats.nbytes, reason=reason)
