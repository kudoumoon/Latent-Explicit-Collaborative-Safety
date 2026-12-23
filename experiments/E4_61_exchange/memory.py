"""Side index only. Records cover observed samples, never free-space certificates."""
import numpy as np

from wms.spatial import Body, EPS, distances

RECORD = np.dtype([("point", "<f8", 3), ("radius", "<f8"), ("address", "<i4"),
                   ("tick", "<i4")])


def write(records, points, tick, address, budget, eye):
    """Append a measured patch. Bound persistent record bytes, keep nearest first.

    Address identifies one frame-patch, not a predicted object's identity.
    The enclosing radius is valid only for this exact set of sampled points.
    """
    capacity = budget // RECORD.itemsize
    if (records.dtype != RECORD or records.ndim != 1 or capacity < 1
            or len(records) > capacity or not 0 <= address < 2**31
            or not 0 <= tick < 2**31 or (records["tick"] > tick).any()
            or (records["address"] == address).any()
            or points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or np.shape(eye) != (3,)
            or not np.isfinite(eye).all()):
        raise ValueError("bad measured patch, time, address or budget")
    points = points.astype(np.float64)
    point = points[np.linalg.norm(points - points.mean(0), axis=1).argmin()]
    radius = np.linalg.norm(points - point, axis=1).max()
    new = np.array([(point, radius, address, tick)], dtype=RECORD)
    rows = np.concatenate([records, new])
    order = np.lexsort((rows["address"], -rows["tick"],
                        np.linalg.norm(rows["point"] - eye, axis=1)))
    return rows[order[:capacity]]


def bounds(records, path):
    """Interval containing min measured-point clearance, for horizontal sweeps."""
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
            or not np.isfinite(path).all() or np.ptp(path[:, 2]) != 0):
        raise ValueError("need horizontal finite path")
    upper = distances(records["point"], path, Body.half) - Body.radius
    return upper - records["radius"], upper


def request(records, path, readable, scores=None):
    """One optional depth request per query. No risk threshold, no write-back.

    If a sampled representative is already penetrating, expose its address.
    Otherwise rank unresolved patches by geometry or a separate locator score.
    None only means no request from this index.
    """
    lo, hi = bounds(records, path)
    if readable.shape != hi.shape or readable.dtype != bool:
        raise ValueError("invalid availability")
    if scores is not None and (scores.shape != hi.shape or not np.isfinite(scores).all()):
        raise ValueError("invalid retrieval scores")
    direct = readable & (hi < -EPS)
    if direct.any():
        index = np.where(direct, hi, np.inf).argmin()
    else:
        possible = readable & (lo < -EPS)
        if not possible.any():
            return None
        index = np.where(possible, lo if scores is None else -scores, np.inf).argmin()
    return int(records["address"][index])


def select_tile(records, path, available, locator):
    """Route a single request to E4.59's 300 depth tiles, independent of risk.

    Frame-patch address = 100 * (tick - 1) + spatial bin. Indexed patches
    cover every valid pixel in their bin. A missing frame-patch leaves the
    tile unresolved, even if every retained patch is far from the sweep.
    """
    if (available.shape != (300,) or available.dtype != bool or locator.shape != (300,)
            or not np.isfinite(locator).all()):
        raise ValueError("invalid source directory")
    address = records["address"]
    if ((address < 0).any() or (address >= 1200).any()
            or len(np.unique(address)) != len(address)
            or (records["tick"] != address // 100 + 1).any()):
        raise ValueError("invalid frame address")
    tile = (address // 400) * 100 + address % 100
    lo, hi = bounds(records, path)
    measured = available[tile] & (hi < -EPS)
    if measured.any():
        return int(tile[np.where(measured, hi, np.inf).argmin()])
    excluded = np.bincount(tile[lo >= -EPS], minlength=300) == 4
    eligible = available & ~excluded
    if not eligible.any():
        return None
    return int(np.where(eligible, locator, -np.inf).argmax())
