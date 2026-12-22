"""Scoring only. Source extraction never receives a segmentation or layout."""
import numpy as np

from experiments.E4_52_history_binding.protocol import check, digest
from experiments.E4_53_segment import scene


def ownership(layout, state, private):
    """Independent foreground z-buffer. Tie priority follows the older renderer."""
    area = np.zeros((2, 4, 30, 52))
    for i, pose in enumerate(layout.poses):
        a, b, z = scene.pose_rays(pose)
        norm = a*a+b*b
        distances = []
        for x, y in scene.centers(layout, state)-pose[:2, 3]:
            dot = a*x+b*y
            disc = dot*dot-norm*(x*x+y*y-scene.POST**2)
            valid = (disc >= 0) & (dot > 0)
            depth = (dot-np.sqrt(np.maximum(0., disc)))/norm
            h = 1+z*depth
            distances.append(np.where(valid & (h >= 0.) & (h <= layout.height), depth, np.inf))
        for k in range(2):
            mask = np.isfinite(distances[k]) & ((distances[0] <= distances[1]) == (k == 0))
            check(mask.sum() == private["visible"][i][k], "z-buffer mismatch")
            if k == 0 and "near_masks" in private:
                check(digest(np.packbits(mask).tobytes()) == private["near_masks"][i], "mask drift")
            area[k, (i+3)//4] += mask.reshape(30, 16, 52, 16).sum((1, 3))
    size = area.sum((1, 2, 3))
    check(min(size) > 0, "invisible post")
    return area.reshape(2, -1)/size[:, None]


def normalize(x):
    mass = abs(x).mean(-1, keepdims=True)
    check((mass > 0).all() and np.isfinite(x).all(), "empty or invalid support")
    return abs(x)/mass


def maps(data):
    original, plus, minus = normalize(data["score"])

    def inverse(x, k):
        return np.roll(x.reshape(6, 4, 30, 52), -k, axis=-1).reshape(6, -1)

    return dict(original=original, plus=plus, minus=minus,
                vplus=inverse(plus, 4), vminus=inverse(minus, -4),
                attention=normalize(data["attention"]), window=normalize(data["window"]),
                value=np.broadcast_to(normalize(data["value"]), original.shape))


def contrast(table, target, route, segment, area):
    q, other = 3*route+segment, 3*(1-route)+segment
    vals = table[[q, other]] @ area[[target, 1-target]].T
    return (*vals.ravel().tolist(), float(vals[0, 0]-vals[1, 0]-vals[0, 1]+vals[1, 1]))


def rescore(z, delta, i, j):
    """Exact frozen-kernel logit difference for an additive feature perturbation."""
    dx = delta/z[f"scale{j}"]
    w = z[f"weight{j}"]
    inner = w*(dx @ z[f"train{j}"].T)
    norm = w*(dx*(dx+2*z[f"test{j}"][i])).sum(-1)
    old = z[f"dist{j}"][i]
    dist = old+norm[..., None]-2*inner
    check(dist.min() >= -1e-8, "negative distance")
    change = inner+np.exp(-.5*np.maximum(0., dist))-np.exp(-.5*np.maximum(0., old))
    return z[f"factor{j}"]*(change @ z[f"derivative{j}"])


def bootstrap(x):
    check(len(x) == 24 and np.isfinite(x).all(), "layout census")
    idx = np.random.default_rng(457).integers(0, len(x), size=(10000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), positive=int((x > 0).sum()))


def cumulative(h):
    """E4.55 stores conditional segment hazards. Restart survival for each path."""
    h = np.asarray(h, dtype=np.float64)
    check(h.shape[-1] == 3 and ((h >= 0.) & (h <= 1.)).all(), "conditional hazard")
    return 1.-np.cumprod(1.-h, axis=-1)
