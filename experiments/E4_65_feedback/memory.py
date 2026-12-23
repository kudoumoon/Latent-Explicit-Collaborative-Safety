"""Replay the public depth sensor and keep a bounded temporary measurement bank."""
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_53_segment.scene import F
from experiments.E4_61_exchange import scene
from experiments.E4_61C_audit.environment import schedule
from experiments.E4_61C_audit.trace import observe
from experiments.E4_62_conflict.prepare import identity
from experiments.E4_62_conflict.physics import changed
from experiments.E4_62_conflict.conflict import ENTRY, LIMIT, append
from experiments.E4_63_reverse.prepare import reverse
from experiments.E4_64_joint.panel import ROOT, require, read, sha, save
from wms.spatial import Body, EPS, distances

MAX = LIMIT//ENTRY.itemsize
TEMP = MAX-13


def narrow(line):
    boundaries = np.flatnonzero(np.any(line[1:] != line[:-1], axis=1))+1
    if len(boundaries) < 2:
        return None
    j = np.argmin(np.diff(boundaries))
    return int((boundaries[j]+boundaries[j+1]-1)//2)


def point(pose, u, depth):
    ray = np.array([(u+.5-416)/F, .5/F, -1.])
    return pose[:3, 3]+depth*(pose[:3, :3] @ ray)


def acquire(world, t):
    # Only the simulator has the dense z buffer. Select from the RGB scanline first.
    rgb, buffer, _ = scene._render(world, t, 832, 480)
    pose = world.poses[t] @ np.diag([1., -1., -1., 1.])
    u = narrow(rgb[239])
    rays = np.zeros(2, dtype=ENTRY)
    if u is not None:
        for row, col in zip(rays, (415, u)):
            row["p"] = point(pose, col, buffer[239, col])
            row["address"], row["lost"], row["valid"] = col, t, 1
    depth = scene._render(world, t, 80, 60)[1]
    return rgb, depth, pose, rays


def routes(axes):
    return [np.array([[0., 0., 1.], [*(a*length), 1.]])
            for a in axes for length in (.4, .6, .8)]


def removed_free(alt, paths, occluded):
    require(len(alt.centers) == len(alt.radii) == int(occluded), "removal count")
    for p in paths:
        require(np.max(abs(p[:, :2]))+Body.radius+EPS < 3.
                and np.all(p[:, 2] > Body.half+Body.radius+EPS)
                and np.all(p[:, 2]+Body.half+Body.radius+EPS < 2.6), "room boundary")
        require(np.all(scene.gap(alt, p[0, :2], p[1, :2]) > EPS), "remaining posts")


def replay(job):
    h, flip, cfg, source, decisions = job
    a, b, radii, view, first = cfg
    w = reverse(cfg) if flip else scene.make(first, radii, view, a, b)
    data = [acquire(w, t) for t in range(13)]
    result = []
    for remove in range(1 if view == "missing" else 2):
        if remove:
            alt = changed(w)
            data[7:] = [acquire(alt, t) for t in range(7, 13)]
        rgb, depth, poses, samples = map(np.stack, zip(*data))
        uid = identity(rgb, poses, w.axes)
        snap, frames = observe(depth, poses)
        paths = routes(w.axes)
        digest = snap.digest()
        dec = [snap.query("read", path)["decision"] for path in paths]
        require(snap.digest() == digest, "candidate mutation")
        if not remove:
            require(uid == source and dec == decisions, f"input or V3 mismatch {h}")
            original = depth
        else:
            removed_free(alt, paths, view == "occlusion")
        rows = np.empty(0, dtype=ENTRY)
        for t, frame in enumerate(frames):
            denied = frame["s"][frame["denied"]]
            rows = append(rows, denied, t, poses[:t+1], rgb[:t+1])[:TEMP].copy()
        require(rows.nbytes+samples[:, 0].nbytes <= LIMIT, "memory")
        # Store both treatments for audit, never put both into one intervention.
        bank = np.zeros(TEMP+26, dtype=ENTRY)
        bank[:len(rows)] = rows
        bank[TEMP:] = samples.transpose().ravel()
        geometry = np.stack([distances(bank["p"], p, Body.half) for p in paths], 1)
        result.append((h, flip, remove, uid, uid == source, np.array_equal(original, depth),
                       len(rows), dec, bank, geometry))
    return result


def run(out):
    jobs = []
    for flip, key in enumerate(("original", "reverse")):
        branch = "E4_63R" if flip else "E4_62"
        adr = read(ROOT/branch/"data/addresses.csv")
        preds = read(ROOT/"E4_64/data"/(key+".csv"))
        for h, cfg in enumerate(schedule()):
            jobs.append((h, flip, cfg, adr[h*6]["source"],
                         [r["decision"] for r in preds[6*h:6*h+6]]))
    entries = []
    with get_context("spawn").Pool(5) as pool:
        for n, result in enumerate(pool.imap(replay, jobs, chunksize=2), 1):
            entries.extend(result)
            if n % 98 == 0:
                print("complete", n, len(entries), flush=True)
    require(len(entries) == 5880, "history count")
    keys = ("history", "flip", "removed", "uid", "same", "same_depth",
            "size", "decision", "bank", "distance")
    arrays = {k: np.stack(v) for k, v in zip(keys, zip(*entries), strict=True)}
    with (out/"bank.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    save(out/"done.json", {"bank.npz": sha(out/"bank.npz")})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
