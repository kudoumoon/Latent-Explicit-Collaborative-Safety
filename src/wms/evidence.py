"""Static vertical extrusions only. No scene handles, labels or future observations."""
from dataclasses import dataclass
import hashlib

import numpy as np

from wms.camera import backproject
from wms.sweep import state, sweep_distance

STEP = .05
RADIUS = 3.
AXIS = np.arange(-90, 91) * STEP
GRID = np.stack(np.meshgrid(AXIS, AXIS, indexing="ij"), -1).reshape(-1, 2)


@dataclass(frozen=True)
class Scan:
    free: np.ndarray
    cells: np.ndarray
    points: np.ndarray
    eye: np.ndarray
    tick: int


def sense(frame, tick):
    """Project fixed grid to nearest column. Horizontal poses, vertical walls."""
    eye = frame['eye'][:2]
    u = frame['camera_to_world']
    delta = GRID - eye
    z = delta @ -u[:2, 2]
    k = frame['K']
    row = frame['depth'].shape[0] // 2
    col = np.rint((delta @ u[:2, 0]) * k[0, 0] / np.maximum(z, .1) + k[0, 2]).astype(int)
    keep = (np.sum(delta**2, axis=1) <= RADIUS**2) & (z > .1)
    ids = np.flatnonzero(keep & (col >= 0) & (col < frame['depth'].shape[1]))
    free = ids[frame['valid'][row, col[ids]] &
               (z[ids] <= frame['depth'][row, col[ids]] - .02)]
    mask = np.zeros_like(frame['valid'])
    mask[row] = frame['valid'][row]
    p = backproject(dict(frame, valid=mask), stride=1)['points'][:, :2]
    p = p[np.sum((p-eye)**2, axis=1) <= RADIUS**2]
    cells = np.rint(p/STEP).astype(int) + len(AXIS)//2
    codes = np.ravel_multi_index(cells.T, (len(AXIS),)*2)
    codes, first = np.unique(codes, return_index=True)
    return Scan(free, codes, p[first], eye.copy(), tick)


class Memory:
    """Sparse arrays sorted by cell. Discard removes all indexed content."""
    def __init__(self):
        self.free = np.empty(0, int)
        self.ft = np.empty(0, np.int32)
        self.cells = np.empty(0, int)
        self.xy = np.empty((0, 2))
        self.ot = np.empty(0, np.int32)

    def digest(self):
        h = hashlib.sha256()
        for a in vars(self).values():
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def write(self, scan, drop=False):
        counts = {}
        for name, stamp, ids in [('free', 'ft', scan.free), ('cells', 'ot', scan.cells)]:
            old = getattr(self, name)
            points = self.xy if name == 'cells' else GRID[old]
            keep = np.sum((points-scan.eye)**2, axis=1) <= RADIUS**2
            if drop:
                keep &= points[:, 0] < 0
            retained = old[keep]
            times = np.full(len(ids), scan.tick, np.int32)
            combined, take = np.unique(np.r_[ids, retained], return_index=True)
            setattr(self, name, combined)
            setattr(self, stamp, np.r_[times, getattr(self, stamp)[keep]][take])
            if name == 'cells':
                self.xy = np.vstack((scan.points, self.xy[keep]))[take]
            if len(combined) > 123**2:
                raise RuntimeError('capacity violated')
            added = len(combined)-len(retained)
            counts[name] = dict(added=added, repeated=len(ids)-added,
                                removed=len(old)-len(retained), live=len(combined))
        counts['conflicts'] = len(np.intersect1d(self.free, self.cells))
        counts['bytes'] = sum(x.nbytes for x in vars(self).values())
        return counts

    def query(self, start, length):
        cmd = ([*start, .85], 0., length, 0., 1.)
        distances = [sweep_distance(cmd, (x, y, y))-.25 for x, y in self.xy]
        idx = int(np.argmin(distances)) if distances else None
        gap = distances[idx] if distances else None
        physical = state(gap) if gap is not None else 'NO_SURFACE'
        x, y = (GRID-start).T
        footprint = np.flatnonzero((x-np.clip(x, 0, length))**2+y**2 <= .25**2+1e-12)
        missing = np.setdiff1d(footprint, self.free, assume_unique=True)
        if physical == 'PENETRATION':
            decision = 'REJECT'
        else:
            decision = 'UNKNOWN' if len(missing) else 'PASS'
        return dict(decision=decision, observed=physical, gap=gap,
                    source=int(self.ot[idx]) if idx is not None else None,
                    missing=len(missing), required=len(footprint))
