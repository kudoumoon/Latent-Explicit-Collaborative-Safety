"""Column summaries store pointers and observed coordinates, never simulator state."""
import numpy as np

from experiments.E4_02_history.analyze import check
from wms.camera import backproject
from wms.spatial import Body, distances

ITEM = np.dtype([('point', '<f8', (3,)), ('row', 'u1')])
MISSING = 255


def column_index(frame, slots=4):
    """Keep observed points in the body band, with up to four representatives per column."""
    cloud = backproject(frame, stride=1)
    xyz = cloud['points']
    check(np.isfinite(xyz).all() and frame['depth'].shape == (60, 80), 'measurement')
    u, v = cloud['pixels'].T
    check(slots in (1, 4), "slots")
    out = np.zeros((80, slots), dtype=ITEM)
    out['row'] = MISSING
    residual = np.maximum(0., np.abs(xyz[:, 2]-1.) - Body.half)
    depth = cloud['axial_depth']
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


def choose(index, slots, path):
    """Return one source frame. No archive or truth is available at query time."""
    check(slots in (1, 4) and index.shape == (13, 80, slots) and index.dtype == ITEM,
          'index dimensions')
    t, u, j = np.where(index['row'] != MISSING)
    if not len(t):
        return None
    items = index[t, u, j]
    ds = distances(items['point'], path, Body.half)
    check(np.isfinite(ds).all(), 'sweep')
    k = ds.argmin()
    return dict(tick=int(t[k]), pixel=[int(u[k]), int(items[k]['row'])],
                gap=float(ds[k]-Body.radius))
