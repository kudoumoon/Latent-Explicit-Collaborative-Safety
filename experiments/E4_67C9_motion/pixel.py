"""C9 pixel controls at the same source addresses as HY.

All statistics use native uint8 RGB converted to FP64 in [0, 1]. Raw tiles
sample the 13 anchor frames. Motion statistics use all 48 consecutive frame
pairs in the observed window. No camera compensation or optical flow fitting.
"""
import numpy as np

from .content import _counts, _GRID, _PERIODS


def _moments(before, after):
    """Per-tile channel moments for one consecutive frame pair.

    Layout [tile y, tile x, channel, row, column]. Spatial derivatives are
    central inside each tile and first-order one-sided at its four edges.
    Positive x points right and positive y down. No cross-tile sampling.
    """
    dt = after - before
    dy, dx = np.gradient((before + after)*.5, axis=(-2, -1), edge_order=1)

    def avg(x):
        return x.mean(axis=(-2, -1))

    return np.concatenate([avg(after), avg(dt), avg(np.abs(dt)), avg(dx*dt),
                           avg(dy*dt), avg(dx*dx), avg(dy*dy), avg(dx*dy)], axis=-1)


def features(rgb):
    """Return raw [13,30,52,432] and motion [13,30,52,24] arrays.

    Raw channels are 12 rows x 12 columns x RGB. Each motion statistic
    occupies three consecutive RGB channels. At slot k > 0, average over
    frame pairs ending at t = 4k-3 through 4k. Slot zero stores frame 0
    mean RGB only, with 21 unavailable change channels coded as zero.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.shape != (49, 360, 624, 3)
            or rgb.dtype != np.uint8):
        raise ValueError('expected 49 native uint8 RGB frames')
    tiles = rgb.reshape(49, 30, 12, 52, 12, 3).transpose(0, 1, 3, 2, 4, 5)
    raw = tiles[::4].reshape(*_GRID, 432).astype(np.float64)
    raw /= 255.
    motion = np.zeros((*_GRID, 24), dtype=np.float64)
    previous = np.ascontiguousarray(tiles[0].transpose(0, 1, 4, 2, 3), dtype=np.float64)
    previous /= 255.
    motion[0, ..., :3] = previous.mean(axis=(-2, -1))
    for t in range(1, 49):
        current = np.ascontiguousarray(tiles[t].transpose(0, 1, 4, 2, 3), dtype=np.float64)
        current /= 255.
        motion[(t+3)//4] += _moments(previous, current)
        previous = current
    motion[1:] /= 4.
    return dict(raw=raw, motion=motion)


def pool(tokens, sites):
    """Three periods and identical weights, masks and 26-column shift to C9-B.

    Compute the full-field mean over all anchors. Local and shifted reads
    use residuals at supported anchors only, with all-missing periods zero.
    """
    w, total = _counts(sites)
    if (not isinstance(tokens, np.ndarray) or tokens.dtype != np.float64
            or tokens.ndim != 4 or tokens.shape[:3] != _GRID or not tokens.shape[3]):
        raise ValueError('expected FP64 [13,30,52,C]')
    width = tokens.shape[-1]
    readings = np.zeros((13, 3, width), dtype=np.float64)
    for t, tile in enumerate(tokens):
        x = tile.reshape(30*52, width)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite pixel descriptor')
        readings[t, 0] = x.mean(axis=0)
        weights = np.stack((w[t], np.roll(w[t], 26, axis=1)))
        readings[t, 1:] = weights.reshape(2, -1) @ (x - readings[t, 0])
    result = np.zeros((3, len(_PERIODS), width), dtype=np.float64)
    for j, period in enumerate(_PERIODS):
        segment = readings[period]
        result[0, j] = segment[:, 0].mean(axis=0)
        active = total[period] > 0
        if active.any():
            result[1:, j] = segment[active, 1:].mean(axis=0)
    return {name: value.reshape(-1) for name, value in zip(('global', 'local', 'shift'), result)}
