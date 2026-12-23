"""Post-hoc evidence attrition audit. Observe the original Python return frames only."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.train import write
from experiments.E4_61_exchange import scene
from wms.spatial import SpatialMemory, distances, Body, EPS
from wms.directed import DirectedMemory
from .environment import replay, measured

ROOT = Path("docs/goal/E4_61C/data")


def observe(depth, poses):
    frames = []

    def probe(frame, event, value):
        if event != "return":
            return
        if frame.f_code is SpatialMemory.update.__code__:
            d = frame.f_locals
            frames.append({k: d[k] for k in ("visible", "accepted", "inside", "s", "active",
                                              "expired", "denied", "joined", "surface", "cap")})
        if frame.f_code is DirectedMemory._step.__code__:
            frames[-1]["retained"] = frame.f_locals["surface"]

    check(sys.getprofile() is None, "profiling active")
    sys.setprofile(probe)
    try:
        snap, _ = replay(depth, poses)
    finally:
        sys.setprofile(None)
    check(len(frames) == 13, "missing frame")
    return snap, frames


def reason(r):
    check(r["raw"]+r["old"] and not r["retained"], "not a loss")
    if r["surface"]:
        return "capacity"
    if r["joined"]:
        return "voxel"
    flags = [k for k in ("sensor", "write", "inside_loss", "left", "denied", "expired") if r[k]]
    check(flags, "unattributed")
    return "+".join(flags)


def count(path, points, frames):
    def mask(x):
        return distances(x, path, Body.half) - Body.radius < -EPS

    prev = 0
    for t, (p, d) in enumerate(zip(points, frames, strict=True)):
        r = {k: int(mask(d[k]["p"]).sum()) for k in
             ("visible", "accepted", "joined", "surface", "retained")}
        old = mask(d["s"]["p"])
        fresh = mask(d["accepted"]["p"])
        r.update(raw=int(mask(p).sum()), old=int(old.sum()), left=int((old & ~d["active"]).sum()),
                 denied=int((old & d["denied"]).sum()), expired=int((old & d["expired"]).sum()),
                 inside_loss=int((fresh & ~d["inside"]).sum()))
        r.update(sensor=r["raw"]-r["visible"], write=r["visible"]-r["accepted"])
        check(prev == r["old"] and d["cap"] == 0 and
              r["raw"] >= r["visible"] >= r["accepted"] >= 0 and
              r["joined"] >= r["surface"] >= r["retained"] and
              r["joined"] == int((fresh & d["inside"]).sum()) +
              int((old & d["active"] & ~d["denied"] & ~d["expired"]).sum()), "stage accounting")
        prev = r["retained"]
        yield dict(tick=t, **r)


def main(out):
    src = ROOT/"environment.csv"
    check(sha(src) == "44d7eefc5220044b2b7cfeceaaa4f8e859f780649f1b9914c7d3a4545adc36c3", "C1")
    with gzip.open(ROOT/"histories.jsonl.gz") as f:
        raw = f.read()
    check(hashlib.sha256(raw).hexdigest() ==
          "b414eefb551fd799093d04b0a52e03d590ad887884b98af487ed1744fb1fc378", "C1 trace")
    trace = [json.loads(line) for line in raw.splitlines()]
    selected = {}
    with src.open() as stream:
        for n, r in enumerate(csv.DictReader(stream)):
            if r["decision"] == "PASS" and r["truth"] == "PENETRATION":
                selected.setdefault(int(r["history"]), []).append((n, r))
    records = []
    for i, subset in selected.items():
        a, b, radii, view, first = trace[i]["settings"]
        world = scene.make(tuple(first), tuple(radii), view, a, b)
        d, poses, _, points = measured(world)
        check(hashlib.sha256(d.tobytes()).hexdigest() == trace[i]["depth_sha"], "depth")
        snap, frames = observe(d, poses)
        check(snap.digest() == trace[i]["snapshot"], "snapshot")
        for n, r in subset:
            path = np.array([[0., 0., 1.], [*(world.axes[int(r["side"])]*float(r["length"])), 1.]])
            ticks = list(count(path, points, frames))
            check(not ticks[-1]["retained"] and snap.query("read", path)["decision"] == "PASS"
                  and sum(t["raw"] > 0 for t in ticks) == int(r["witness_frames"]), "witness")
            last = max(t["tick"] for t in ticks if t["raw"]+t["old"])
            for t in ticks:
                records.append(dict(case=n, history=i, **t,
                                    last_loss=reason(t) if t["tick"] == last else ""))
        if len(records) % 260 == 0:
            print(i, len(records), flush=True)
    check(len(selected) == 182 and len(records) == 252*13, "coverage")
    write(out/"loss.csv", records)
    store(out/"done.json", dict(files={"loss.csv": sha(out/"loss.csv")}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
