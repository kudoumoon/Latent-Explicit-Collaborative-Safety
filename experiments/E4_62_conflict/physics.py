"""All real depth queries are scored only after address selection."""
import csv
from dataclasses import replace
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.physical import verify, supervision
from experiments.E4_59_recheck.train import write
from experiments.E4_61_exchange import scene
from experiments.E4_61C_audit.environment import schedule
from experiments.E4_61C_audit.trace import observe
from wms.spatial import EPS
from .prepare import TRACE, PIN
from .conflict import directory, query


def changed(world):
    return replace(world, centers=world.centers[2:].copy(), radii=world.radii[2:].copy())


def run(job):
    out, i, cfg, depth_hash, snapshot, decisions = job
    angle, approach, radii, view, first = cfg
    w = scene.make(first, radii, view, angle, approach)
    data = [scene.observe(w, t) for t in range(13)]
    answers = []
    for removal in range(1 if view == "missing" else 2):
        if removal:
            w = changed(w)
            data[7:] = [scene.observe(w, t) for t in range(7, 13)]
        rgb, depth, pose = map(np.stack, zip(*data))
        if not removal:
            prior_rgb, prior_depth = rgb, depth
        rgb_changed = not np.array_equal(prior_rgb, rgb)
        depth_changed = not np.array_equal(prior_depth, depth)
        snap, frames = observe(depth, pose)
        if not removal:
            check(hashlib.sha256(depth.tobytes()).hexdigest() == depth_hash and
                  snap.digest() == snapshot, "static drift")
        rows = directory(frames, pose, rgb)
        locked = []
        for j in range(6):
            side, t = divmod(j, 3)
            length = (.4, .6, .8)[t]
            path = np.array([[0., 0., 1.], [*(length*w.axes[side]), 1.]])
            chosen, mask, stale = query(rows, path, [462, i, j])
            verdict = snap.query("read", path)["decision"]
            check(removal or verdict == decisions[j], "V3 decision mismatch")
            locked.append((path, chosen, mask, stale, verdict))
        tiles = []
        for j, (path, chosen, mask, stale, verdict) in enumerate(locked):
            gap, _ = supervision(depth, pose, path)
            if removal:
                check(np.all(scene.gap(w, path[0, :2], path[1, :2]) > EPS), "removal truth")
            record = dict(case=6*i+j, removed=removal, v3=verdict, bytes=rows.nbytes,
                          new_rgb=int(rgb_changed), new_depth=int(depth_changed),
                          admissible=int(mask.sum()), delayed=int(stale))
            for key, tile in chosen.items():
                record[key] = tile
                v = verify(depth, pose, path, tile) if tile >= 0 else None
                check(v is None or (mask[tile] and abs(v-gap[tile]) < 1e-10), "tile mismatch")
                record[key+"_gap"] = v
            answers.append(record)
            tiles.append((gap, mask))
        if not removal:
            with (out/f"{i}.npz").open("xb") as f:
                np.savez_compressed(f, depth=depth, pose=pose, axes=w.axes,
                                    gaps=np.stack([v[0] for v in tiles]),
                                    mask=np.stack([v[1] for v in tiles]))
    return answers, sha(out/f"{i}.npz")


def main(out):
    with gzip.open(TRACE) as f:
        raw = f.read()
    data = TRACE.parent/"environment.csv"
    check(hashlib.sha256(raw).hexdigest() == PIN and
          sha(data) == "44d7eefc5220044b2b7cfeceaaa4f8e859f780649f1b9914c7d3a4545adc36c3", "C1")
    trace = [json.loads(v) for v in raw.splitlines()]
    with data.open() as f:
        decisions = [r["decision"] for r in csv.DictReader(f)]
    jobs = [(out, i, config, trace[i]["depth_sha"], trace[i]["snapshot"], decisions[6*i:6*i+6])
            for i, config in enumerate(schedule())]
    files, records = {}, []
    with get_context("spawn").Pool(6) as pool:
        for i, (rows, pin) in enumerate(pool.imap(run, jobs)):
            records.extend(rows)
            files[i] = pin
            if (i+1) % 98 == 0:
                print(i+1, len(records), flush=True)
    check(len(files) == 1764 and len(records) == 17640 and
          sum(r["removed"] for r in records) == 7056, "census")
    write(out/"physical.csv", records)
    store(out/"done.json", dict(files=files, table=sha(out/"physical.csv")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
