"""Project committed V3 surface addresses into an action without updating the snapshot."""
import numpy as np

from wms.history_address import address

FOCAL = 640*480/720
GRID = (4, 30, 52)


def project(points, dx):
    x, y, z = points.T
    if not (np.isfinite(points).all() and np.isfinite(dx)):
        raise ValueError('projection')
    front = y > 0
    u, v = np.zeros_like(y, dtype=float), np.zeros_like(y, dtype=float)
    u[front] = 416+FOCAL*(x[front]-dx)/y[front]
    v[front] = 240+FOCAL*(1-z[front])/y[front]
    inside = front & (u >= 0) & (u < 832) & (v >= 0) & (v < 480)
    return inside, u, v


def support(points, source, dx):
    """Sparse target map. Missing targets have zero eligible history tokens."""
    if (points.ndim != 2 or points.shape[1] != 3 or source.shape != (len(points),)
            or source.dtype.kind not in 'iu' or np.any((source < 0) | (source >= 6240))):
        raise ValueError('invalid support input')
    present = project(points, 0.)[0]
    future, u, v = project(points, dx)
    ix = future & ~present
    row, col = (v[ix]//16).astype(int), (u[ix]//16).astype(int)
    cells = row*52+col
    y = points[ix, 1]
    src = source[ix]
    out = []
    for cell in np.unique(cells):
        rr, cc = divmod(int(cell), 52)
        direct = cells == cell
        front = y[direct].min()
        near = abs(y-front) <= .05
        hood = (abs(row-rr) <= 1) & (abs(col-cc) <= 1)
        tokens = np.unique(src[hood & near])
        out.append(dict(cell=int(cell), y=float(front), direct=np.unique(src[direct & near]).tolist(),
                        tokens=tokens.tolist(), times=np.unique(tokens//1560).tolist()))
    return out


def proposal(surface, positions):
    """Accept only the retained surface and the four physical command poses."""
    sources = np.ravel_multi_index(address(surface['t'], surface['pixel']).T, GRID)
    if len(positions) != 4:
        raise ValueError('time axis')
    return [support(surface['p'], sources, x) for x in positions]
