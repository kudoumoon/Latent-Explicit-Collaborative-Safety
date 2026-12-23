"""Development-only conflict directory. No geometry is promoted to active V3."""
import numpy as np

from experiments.E4_53_segment.scene import K
from wms.spatial import Body, EPS, distances

ENTRY = np.dtype([("p", "<f8", 3), ("r", "<f8"), ("address", "<u2"),
                  ("lost", "u1"), ("difference", "u1"), ("valid", "u1"), ("pad", "u1", 3)])
LIMIT = 6000
CAPACITY = LIMIT // ENTRY.itemsize


def color(p, pose, image):
    x, y, z = (p-pose[:3, 3]) @ pose[:3, :3]
    if z >= -.05:
        return None
    u, v = np.rint([K[0, 0]*x/(-z)+K[0, 2], K[1, 1]*y/z+K[1, 2]]).astype(int)
    if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
        return image[v, u].astype(int)
    return None


def append(rows, revoked, tick, poses, rgb):
    """Only admitted prior source frames are readable. Frame 0 has no 4-frame archive slot."""
    data = revoked[revoked["t"] > 0]
    if np.any(data["t"] >= tick) or len(poses) != tick+1 or len(rgb) != tick+1:
        raise ValueError("noncausal directory")
    addr = (data["t"]-1)*100 + data["pixel"]//480*10 + data["pixel"]%80//8
    unique = np.unique(addr)
    new = np.zeros(len(unique), dtype=ENTRY)
    for i, a in enumerate(unique):
        pts = data["p"][addr == a]
        p = pts[np.linalg.norm(pts-pts.mean(0), axis=1).argmin()]
        new["p"][i], new["r"][i] = p, np.linalg.norm(pts-p, axis=1).max()
        new["address"][i], new["lost"][i] = a, tick
        k = int(a)//100+1
        before = color(p, poses[k], rgb[k])
        after = color(p, poses[tick], rgb[tick])
        if before is not None and after is not None:
            new["valid"][i] = 1
            new["difference"][i] = abs(before-after).max()
    combined = np.concatenate([rows, new])
    order = np.lexsort((combined["address"], np.linalg.norm(combined["p"]-poses[tick, :3, 3], axis=1),
                        -combined["lost"].astype(int)))
    return combined[order[:CAPACITY]]


def directory(frames, poses, rgb):
    rows = np.empty(0, dtype=ENTRY)
    for t, d in enumerate(frames):
        rows = append(rows, d["s"][d["denied"]], t, poses[:t+1], rgb[:t+1])
    if rows.nbytes > LIMIT or not np.isfinite(rows["p"]).all() or not np.isfinite(rows["r"]).all():
        raise ValueError("index")
    return rows


def query(rows, path, seed):
    gap = distances(rows["p"], path, Body.half)-Body.radius
    lower = gap-rows["r"]
    feasible = lower < -EPS
    address = rows["address"].astype(int)
    ids = address//400*100+address%100
    mask = np.zeros(300, bool)
    mask[ids[feasible]] = True
    picked = dict(rep=-1, bound=-1, random=-1, rgb=-1)
    if mask.any():
        for k, score in (("rep", gap), ("bound", lower)):
            picked[k] = int(ids[np.where(feasible, score, np.inf).argmin()])
        picked["random"] = int(np.random.default_rng(seed).choice(np.flatnonzero(mask)))
        color_ok = np.flatnonzero(feasible & (rows["valid"] == 1))
        if color_ok.size:
            order = np.lexsort((gap[color_ok], rows["difference"][color_ok]))
            picked["rgb"] = int(ids[color_ok[order[0]]])
    return picked, mask, bool(np.any(gap < -EPS))
