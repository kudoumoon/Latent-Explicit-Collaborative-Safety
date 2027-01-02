"""C68. One camera tick and one paid depth strip at a time, no future poses."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.action_budget import prioritize
from wms.direct_recall import FRAMES, HistoryIndex, Movement, first, nominations
from wms.interaction import Interaction, Request
from wms.v4 import Proof
from . import t3_home as h
from .c65 import BASE, save
from .t3_link import SOURCES, SEEDS, bands, checked, proximity, require


def read_npz(path, digest):
    with np.load(io.BytesIO(checked(path.read_bytes(), digest))) as data:
        return dict(data)


def field(data, mode, fold, pose0, motion):
    rows = []
    for seed in SEEDS:
        prefix = f"{fold}_{seed}_{SOURCES[mode]}"
        x = data[prefix]
        mass, vote = data[prefix+"_mass"]
        rows.append((x, mass*vote, proximity(x, pose0[:3, :3], motion)))

    def project(t, pose, k):
        relative = np.linalg.solve(pose, pose0)
        weights = np.zeros(624)
        for x, prior, kernel in rows:
            score = prior*kernel[t+3:].max(0)
            weights += bands.raster(bands.position(x, t), k, relative, score)
        return weights
    return project


def replay(request, core, project, k, origin, motion, sensor):
    tx = Interaction(request, advisory=True, limit=17*40)
    memory = h.SpatialMemoryV4()
    prev = hint = None
    steps = []
    for t in range(1, 18):
        pose, read = sensor(t)
        repeat = h.reproject(hint, pose, k)
        cols = prioritize(core[t-1], 1., project(t, pose, k), repeat)[0]
        ticket = tx.issue(t/24, cols)
        z = read(cols)
        prev, hint, response, arrivals, ref = h.observe(
            memory, request.key, t, z, cols, pose, k, origin, motion, prev)
        warn = bool(arrivals)
        choice = tx.settle(ticket, Proof(request.key, "UNKNOWN", "conditional_only"),
                           timely=True, warning=warn, retry=not warn and t < 17)
        require(choice == response and warn == bool(ref), "warning mismatch")
        steps.append(dict(t=t, cols=cols, repeat=repeat, strength=hint.strength,
                          digest=hashlib.sha256(z.tobytes()).hexdigest(), proof=ref))
        if tx.result:
            break
    require(tx.result.state == "UNKNOWN" and not tx.committed, "unsafe escalation")
    return dict(request=request.key, steps=steps, paid=tx.paid, committed=tx.committed,
                state=tx.result.state, warning=tx.result.action == "WARN")


def capture(stream):
    depth, poses = stream
    previous = 0
    paid = True

    def sensor(t):
        nonlocal previous, paid
        require(paid and t == previous+1 and t <= 17, "noncausal camera access")
        previous, paid = t, False

        def read(cols):
            nonlocal paid
            require(not paid and previous == t and len(set(cols)) == len(cols) == 40 and
                    min(cols) >= 0 and max(cols) < 624, "invalid purchase")
            paid = True
            return depth[t][:, cols]
        return poses[t], read
    return sensor


def run(out, root, bank, sealed, prior):
    jobs = json.loads((BASE/"c53/jobs.json").read_bytes())["runs"]
    pins = next(j["files"] for j in jobs if j["mode"] == "v2")
    cases = json.loads(checked((sealed/"sealed.json").read_bytes(), pins["sealed.json"]))
    prep = Path((bank/"e469prepare2/run").read_text().strip())
    raw = checked((prep/"inventory.sha256").read_bytes(),
                  "da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b")
    inputs = {line[66:]: line[:64] for line in raw.decode().splitlines()}
    windows = h.c.bookings(bank)
    logs, group = [], {}
    for i, zs, poses, k, motion, _, _ in h.c.series(root, bank):
        if str(i) not in cases:
            continue
        pred = f"pred{i}.npz"
        data = read_npz(sealed/pred, pins[pred])
        path = f"requests/{i:03}.npz"
        req = read_npz(prep/path, inputs[path])
        require(np.array_equal(req["k"], k) and np.allclose(req["action"], req["basis"]@motion)
                and np.allclose(req["pose"][24:], np.eye(4), atol=1e-8, rtol=0), "registration")
        z = req["z"]
        require(z.shape == (49, 30, 52) and z.dtype == np.float32, "sensor")
        z.setflags(write=False)
        snapshot = hashlib.sha256(z.tobytes()+poses[0].tobytes()+k.tobytes()).hexdigest()
        group[i] = (snapshot, poses[0], k, motion, data, json.loads(data.pop("record").item()),
                    (zs, poses))
        if i % 2 == 0:
            continue
        require(sorted(group) == [i-1, i] and group[i-1][0] == snapshot, "unpaired history")

        def access(version, slot):
            require(version == snapshot, "unbound history")
            f, cell = divmod(slot, 1560)
            return float(z[FRAMES[f]].flat[cell])

        index = HistoryIndex(snapshot, k, poses[0, :3, :3], access)
        base = bytes(index.bits), tuple(index.hot)
        for arm in ("H", "G"):
            name = SOURCES[arm]
            scores = [g[5][name]["probability"] for g in group.values()]
            j = i-1 + first(scores)
            for rank, key in enumerate((j, j^1)):
                version, pose0, intrinsics, action, features, signals, stream = group[key]
                slots = nominations(signals[name])
                movement = Movement((0., 0., 0.), (*action, 0.), 1.)
                before = index.memory.query(version, movement, decision_s=2.)
                found, missing = index.recall(version, slots, access, movement)
                require(not missing and len(found) == len(set(slots)), "recall")
                fold = cases[str(key)]["fold"]
                rec = replay(Request(version, str(key), len(logs)), windows[key][str(fold)][0]["core"],
                             field(features, arm, fold, pose0, action), intrinsics, pose0[:3, 3],
                             action, capture(stream))
                require(base == (bytes(index.bits), tuple(index.hot)) and
                        before == index.memory.query(version, movement, decision_s=2.), "mutation")
                rec.update(i=key, arm=arm, rank=rank, probability=signals[name]["probability"],
                           slots=[c.slot for c in found], restored=sum(c.status == "indexed"
                                                                      for c in found))
                logs.append(rec)
        print("pair", i//2, flush=True)
        group.clear()
    require(not group and len(logs) == 32, "unclosed pairs")
    save(out/"orders.json", logs)
    grade(out, root, bank, prior)


def grade(out, root, bank, prior):
    logs = json.loads((out/"orders.json").read_bytes())
    jobs = json.loads((BASE/"c65/jobs.json").read_bytes())["runs"]
    pin = next(j["files"]["orders.json"] for j in jobs if j["mode"] == "history")
    old = json.loads(checked((prior/"orders.json").read_bytes(), pin))
    refs = {(r["i"], r["name"]): r["steps"] for r in old if r["width"] == 40}
    summary = []
    for i, zs, poses, k, motion, _, note in h.c.series(root, bank):
        for r in logs:
            if r["i"] != i:
                continue
            previous = None
            records = refs[i, "field"+r["arm"]]
            for a, b in zip(r["steps"], records, strict=True):
                require(all(a[k] == b[k] for k in ("t", "cols", "digest", "repeat", "proof")),
                        "C65 drift")
                t = a["t"]
                z = zs[t][:, a["cols"]]
                require(a["digest"] == hashlib.sha256(z.tobytes()).hexdigest(), "changed depth")
                now = h.c.physical(z, a["cols"], k, poses[t], poses[0, :3, 3], motion)
                ref = h.c.paired(previous, now, t) if t > 1 else None
                require(ref == a["proof"] and (not ref or t == len(records)), "invalid support")
                previous = now
            tick = t if ref else None
            require(bool(tick) == r["warning"] and (tick or t == 17), "termination")
            summary.append(dict(i=i, arm=r["arm"], truth=note["label"], tick=tick,
                                timely=bool(tick and tick+4 in note["issue"]), ref=ref))
    require(len(summary) == len(logs), "unscored")
    save(out/"home.json", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
