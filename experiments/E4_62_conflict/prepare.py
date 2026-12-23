"""Rebuild C1; separate the candidate-free observed sequence from depth and evaluation."""
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_61C_audit.environment import schedule
from experiments.E4_61_exchange import scene

TRACE = Path("docs/goal/E4_61C/data/histories.jsonl.gz")
PIN = "b414eefb551fd799093d04b0a52e03d590ad887884b98af487ed1744fb1fc378"


def identity(rgb, pose, axes):
    check(rgb.shape == (13, 480, 832, 3) and rgb.dtype == np.uint8 and
          pose.shape == (13, 4, 4) and axes.shape == (2, 2) and
          pose.dtype == axes.dtype == np.float64, "schema")
    h = hashlib.sha256()
    for a in (rgb, pose, axes):
        h.update(a.tobytes())
    return h.hexdigest()


def rebuild(job):
    out, i, config, expected = job
    angle, approach, radii, view, first = config
    world = scene.make(first, radii, view, angle, approach)
    rgb, depth, pose = [np.stack(v) for v in zip(*(scene.observe(world, j) for j in range(13)))]
    check(hashlib.sha256(depth.tobytes()).hexdigest() == expected, "C1 depth drift")
    uid = identity(rgb, pose, world.axes)
    with (out/f"{i}.npz").open("xb") as stream:
        np.savez_compressed(stream, rgb=rgb, pose=pose, axes=world.axes)
    return i, uid, sha(out/f"{i}.npz")


def main(out):
    with gzip.open(TRACE) as f:
        raw = f.read()
    check(hashlib.sha256(raw).hexdigest() == PIN, "trace")
    trace = [json.loads(line) for line in raw.splitlines()]
    grid = schedule()
    check(len(trace) == len(grid) == 1764 and all(t["number"] == i and
          json.loads(json.dumps(grid[i])) == t["settings"] for i, t in enumerate(trace)), "grid")
    jobs = [(out, i, g, trace[i]["depth_sha"]) for i, g in enumerate(grid)]
    entries, files = {}, {}
    with get_context("spawn").Pool(6) as pool:
        for i, uid, pin in pool.imap(rebuild, jobs):
            entries.setdefault(uid, []).append(i)
            files[str(i)] = pin
            if (i+1) % 98 == 0:
                print(i+1, len(entries), flush=True)
    check(len(files) == 1764, "census")
    store(out/"done.json", dict(files=files, entries=entries, trace=PIN))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
