"""C11-B6. Rank B4 addresses from one RGB history and only its final depth.

Static reprojection predicts a colour where a final-frame surface lands.
The z-buffer only resolves collisions among those projected surfaces. It
cannot establish what was visible in the earlier observation.
"""
import numpy as np

from wms.safemove import require
from . import paired_check
from .ray import COLS, HEIGHT, ROWS, TICKS, TILE, WIDTH


CENTRES = slice(TILE//2, None, TILE)
PIXELS = HEIGHT * WIDTH


def _sources(k, pose, tick, xyz, source):
    """Return old pixel IDs and their winning final-frame raster IDs."""
    # One camera and N static predictions. B5 applies z > .05, rounds with
    # rint and rejects projections outside the raster without clamping.
    y, x, z = paired_check._project(k, pose, np.array([tick]), xyz[None],
                                     np.ones(1, dtype=bool))
    inside = y[0] >= 0
    dst = y[0, inside]*WIDTH + x[0, inside]
    z = z[0, inside]
    nearest = np.full(PIXELS, np.inf)
    np.minimum.at(nearest, dst, z)
    front = z == nearest[dst]
    winner = np.full(PIXELS, PIXELS, dtype=np.int32)
    np.minimum.at(winner, dst[front], source[inside][front])
    valid = np.flatnonzero(winner != PIXELS)
    return valid, winner[valid]


def rank(rgb, last_depth, k, pose) -> dict[str, np.ndarray]:
    """Six float64 scores in B4 tick, tile-row, tile-column order.

    warp, patch and mean use -1 for missing comparisons. mask is 1 at a
    covered centre, 0 otherwise. patch always charges the full 12x12 area.
    mean only charges pixels with a projected colour in the tile. raw and
    median compare unwarped centre colours to tick 48 and to the per-channel
    median over all 13 sampled ticks, respectively.
    """
    require(rgb.shape == (49, HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8,
            'B6 RGB history')
    require(last_depth.shape == (HEIGHT, WIDTH), 'B6 final depth only')
    d = np.asarray(last_depth, dtype=np.float64).ravel()
    require(np.isfinite(d).all() and (d >= 0.).all(), 'B6 final axial depth')
    # The scorer uses only frame indices. Supply the protocol cadence to
    # reuse B5 camera validation. The caller checks the recording clock.
    k, pose, _ = paired_check._calibration(k, pose, np.arange(49)/24)
    source = np.flatnonzero(d > 0.)
    y, x = np.divmod(source, WIDTH)
    xyz = paired_check._xyz(k, pose, -1, y, x, d[source])

    centres = rgb[::4, CENTRES, CENTRES].astype(np.float64)
    raw = np.abs(centres[:-1]-centres[-1]).mean(-1) / 255.
    median = np.abs(centres[:-1]-np.median(centres, axis=0)).mean(-1) / 255.
    warp, mask, patch = (np.empty_like(raw) for _ in range(3))
    mean = np.full_like(raw, -1.)
    final = rgb[-1].reshape(PIXELS, 3)
    for slot, tick in enumerate(TICKS[:-1]):
        dst, src = _sources(k, pose, tick, xyz, source)
        old = rgb[tick].reshape(PIXELS, 3)
        delta = np.subtract(old[dst], final[src], dtype=np.int16)
        # Sum integer differences before normalisation to preserve exact ties.
        error = np.full(PIXELS, -1, dtype=np.int16)
        error[dst] = np.abs(delta).sum(-1, dtype=np.int16)
        centre = error.reshape(HEIGHT, WIDTH)[CENTRES, CENTRES]
        mask[slot] = centre >= 0
        warp[slot] = np.where(centre >= 0, centre / (3.*255), -1.)
        cells = error.reshape(ROWS, TILE, COLS, TILE)
        count = (cells >= 0).sum(axis=(1, 3))
        total = np.maximum(cells, 0).sum(axis=(1, 3))
        patch[slot] = np.where(count > 0, total / (3.*255*TILE*TILE), -1.)
        np.divide(total, 3.*255*count, out=mean[slot], where=count > 0)
    return dict(warp=warp.ravel(), mask=mask.ravel(), raw=raw.ravel(),
                median=median.ravel(), patch=patch.ravel(), mean=mean.ravel())
