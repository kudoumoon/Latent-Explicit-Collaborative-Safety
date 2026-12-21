"""Blind, fixed queries. No access to layouts, truth, Z-buffer or V3."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from .audit import accepted, decode
from .capture import pose_input
from .pack import items
from .scene import BODY, LENGTHS

TIMES = (slice(0, 1), slice(1, 5), slice(5, 9), slice(9, 13))
TOKENS = 30 * 52


def actions(x, panel):
    delta = x["commands"][:, :, -1, :3, 3] - x["pose"][-1, :3, 3]
    if panel == "ue":
        points = delta[:, 0, :].reshape(-1, 2, 3)
        ends = np.array([.46, .92])
    else:
        points = delta[:, [3, 2, 0]]
        ends = np.array(LENGTHS)
    axes = points[:, -1, :2] / ends[-1]
    check(np.allclose(np.linalg.norm(axes, axis=1), 1., atol=1e-6, rtol=0)
          and np.allclose(points[..., 2], 0., atol=1e-6)
          and np.allclose(axes[:, None, :] * ends[:, None], points[..., :2], atol=1e-6),
          "straight nested paths required")
    result = np.empty((*points.shape[:2], 4))
    result[..., :2] = axes[:, None]
    result[..., 2], result[..., 3] = np.r_[0., ends[:-1]], ends
    return result


def shell(action):
    """Midpoints in S(end) minus S(start), relative to the capsule centre."""
    x, y, start, end = action
    a, b, c = np.indices((5, 9, 9)).reshape(3, -1)
    lateral = BODY * ((b + .5) * (2 / 9) - 1)
    z = (.30 + BODY) * ((c + .5) * (2 / 9) - 1)
    cap2 = BODY**2 - lateral**2 - np.maximum(abs(z) - .30, 0.)**2
    keep = cap2 > 0
    along = start + (a[keep] + .5) * ((end - start) / 5) + np.sqrt(cap2[keep])
    side = lateral[keep]
    return np.column_stack((x*along - y*side, y*along + x*side, z[keep])), b[keep] // 3


def projection(points, bands, cv, K):
    """Mean over visible samples in each stripe. No claim of visibility past occlusion."""
    uvw = ((points - cv[:3, 3]) @ cv[:3, :3]) @ K.T
    front = uvw[:, 2] > 0
    ij = (uvw[front, :2] / uvw[front, 2:] + .5) / 16
    ok = ((ij >= 0) & (ij < [52, 30])).all(axis=1)
    i, j = np.floor(ij[ok]).astype(np.int64).T
    ix = bands[front][ok] * TOKENS + j * 52 + i
    counts = np.bincount(ix, minlength=3*TOKENS).reshape(3, TOKENS)
    total = counts.sum(1)
    mask = np.zeros(counts.shape, dtype=float)
    np.divide(counts, total[:, None], where=total[:, None] > 0, out=mask)
    return mask, total


def masks(poses, camera, actions_):
    cv = pose_input(poses)
    layout = (len(cv), *actions_.shape[:2], 3)
    weights = np.empty((*layout, TOKENS))
    counts = np.empty(layout, dtype=np.int32)
    for p, s in np.ndindex(*actions_.shape[:2]):
        xyz, band = shell(actions_[p, s])
        xyz += cv[-1, :3, 3]
        for t, matrix in enumerate(cv):
            weights[t, p, s], counts[t, p, s] = projection(xyz, band, matrix, camera)
    # A never-observed stripe remains an empty sum and has zero support in the log.
    # Do not transfer mass from the other stripes or substitute the current view.
    return weights, counts


def times(a):
    return np.stack([a[t].mean(axis=0) for t in TIMES])


def local(weights, tokens, exact=False):
    n, p, s, b, cells = weights.shape
    check(tokens.shape[:2] == (n, cells), "temporal or spatial grid")
    contrast = tokens - tokens.mean(1, keepdims=True)
    reads = weights.reshape(n, -1, cells) @ contrast
    if exact:
        reads = times(reads)
    return reads.reshape(4, p, s, b, -1).transpose(1, 2, 0, 3, 4).reshape(p, s, -1)


def grid(tokens):
    return tokens.reshape(len(tokens), 2, 15, 4, 13, -1).mean((2, 4)).flatten()


def vectors(x, h, z, panel, scores):
    act = actions(x, panel)
    w13, counts = masks(x["pose"], x["camera"], act)
    w4 = times(w13)
    rgb = x["rgb"].reshape(13, 30, 16, 52, 16, 3).mean((2, 4)).reshape(13, TOKENS, 3)/255.
    hidden = h.double().numpy().reshape(4, TOKENS, 2048)
    latent = z.double().numpy().transpose(1, 2, 3, 0).reshape(4, TOKENS, 32)
    official = np.array([v["p"] for v in scores])
    safety = official[:, 0].reshape(-1, 2) if panel == "ue" else official[:, [3, 2, 0]]
    check(safety.shape == act.shape[:2] and ((safety >= 0) & (safety <= 1)).all(), "raw safety")
    return dict(action=act, support=counts, p=safety, b33=local(w4, hidden),
                vae=local(w4, latent), rgb=local(w4, times(rgb)),
                rgb_exact=local(w13, rgb, True), current=grid(rgb[-1:]), global_b33=grid(hidden))


def extract(out, pack, pin, root, capture_pin):
    torch.set_num_threads(2)
    check(sha(root/"capture.json") == capture_pin, "capture pin")
    index, report = accepted(pack, pin, root)
    hashes = {}
    for uid, x in items(pack, pin):
        rec, h, z = decode(root, uid, index, report, x)
        value = vectors(x, h, z, index["panel"], rec["scores"])
        check(all(np.isfinite(v).all() for v in value.values()), "invalid feature")
        path = out/(uid+".npz")
        with path.open("xb") as stream:
            np.savez(stream, **value)
        hashes[uid] = sha(path)
        print("extracted", len(hashes), uid, hashes[uid], flush=True)
    store(out/"features.json", dict(panel=index["panel"], inputs=pin, capture=capture_pin,
                                    entries=hashes))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5])
