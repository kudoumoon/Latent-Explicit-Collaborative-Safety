"""Online state for P4. No renderer, labels, candidate writes or frame archive."""
import numpy as np
from wms.evidence import GRID, Memory, RADIUS


class Packed(Memory):
    """Slot 0 is newest. Source -1 is empty. Only usable for short episodes."""

    def __init__(self):
        super().__init__()
        self.xy = np.zeros((0, 2, 2), np.float32)
        self.ot = np.empty((0, 2), np.int16)

    def write(self, scan, mode):
        if mode not in ('LATEST', 'PREV', 'OLD') or not 0 <= scan.tick < 32768:
            raise ValueError('unsupported policy or source tick')
        inside = np.sum((GRID[self.free] - scan.eye)**2, axis=1) <= RADIUS**2
        ticks = np.full(len(scan.free), scan.tick, np.int32)
        self.free, index = np.unique(np.r_[scan.free, self.free[inside]], return_index=True)
        self.ft = np.r_[ticks, self.ft[inside]][index]

        keep = (self.ot >= 0) & (np.sum((self.xy - scan.eye)**2, axis=-1) <= RADIUS**2)
        live = keep.any(axis=1)
        cells = np.union1d(self.cells[live], scan.cells).astype(np.int64)
        stamp = np.full((len(cells), 2), -1, np.int16)
        xy = np.zeros((len(cells), 2, 2), np.float32)
        # Pack surviving observations newest first, even when slot zero expired.
        src, slot = np.nonzero(keep)
        dst = np.searchsorted(cells, self.cells[src])
        col = (slot == 1) & keep[src, 0]
        stamp[dst, col.astype(int)] = self.ot[src, slot]
        xy[dst, col.astype(int)] = self.xy[src, slot]
        put = np.searchsorted(cells, scan.cells)
        if mode != 'LATEST':
            shift = put if mode == 'PREV' else put[stamp[put, 1] < 0]
            stamp[shift, 1] = stamp[shift, 0]
            xy[shift, 1] = xy[shift, 0]
        stamp[put, 0], xy[put, 0] = scan.tick, scan.points
        assert len(cells) <= 123**2 and len(self.free) <= 123**2
        assert np.all(stamp[:, 0] > stamp[:, 1]) and np.isfinite(xy).all()
        evicted = int(((self.ot >= 0) & ~keep).sum())
        overwritten = int(keep.sum() + len(put) - (stamp >= 0).sum())
        self.cells, self.ot, self.xy = cells, stamp, xy
        size = sum(a.nbytes for a in vars(self).values())
        assert size == 28 * len(cells) + 12 * len(self.free)
        return dict(bytes=size, occupied=len(cells), second=int((stamp[:, 1] >= 0).sum()),
                    free=len(self.free), out_of_radius=evicted, overwritten=overwritten)

    def view(self, slot=None):
        """Temporary unpacked arrays, never kept across queries."""
        ok = self.ot >= 0
        if slot is not None:
            ok[:, 1-slot] = False
        m = Memory()
        m.free, m.ft = self.free, self.ft
        m.xy, m.ot = self.xy[ok].astype(np.float64), self.ot[ok]
        m.cells = self.cells[np.nonzero(ok)[0]]
        return m
