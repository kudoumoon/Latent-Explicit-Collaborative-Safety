"""Full reversal replay. Snapshot is read-only across all six candidate queries."""
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_59_recheck.physical import supervision, verify
from experiments.E4_61C_audit.environment import measured, independent_truth, schedule
from experiments.E4_61C_audit.trace import observe, count, reason
from experiments.E4_62_conflict.conflict import directory, query
from experiments.E4_63_transfer.record import C, D, check, pins, read, sha, write
from .prepare import reverse, identity, store
from wms.spatial import EPS

PREP = "41c614a09a0cae4ec05f4f76af97cf7816ddacdd0901115a700692d65ea12a80"


def last(v):
    return max(np.flatnonzero(v).tolist(), default=-1)


def run(job):
    out, root, i, cfg, file_hash, depth_hash, uid = job
    world = reverse(cfg)
    path = root/f"{i}.npz"
    check(sha(path) == file_hash, "prep")
    with np.load(path) as data:
        rgb = data["rgb"]
        check(identity(rgb, data["pose"], data["axes"]) == uid
              and np.array_equal(world.axes, data["axes"])
              and np.array_equal(world.poses @ np.diag([1., -1., -1., 1.]), data["pose"]), "pose")
    d, poses, counts, points = measured(world)
    check(hashlib.sha256(d.tobytes()).hexdigest() == depth_hash, "depth")
    snap, frames = observe(d, poses)
    digest = snap.digest()
    index = directory(frames, poses, rgb)
    locked, rows, masks, gaps, losses = [], [], [], [], []
    for j in range(6):
        k, t = divmod(j, 3)
        length = (.4, .6, .8)[t]
        route = np.array([[0., 0., 1.], [*(length*world.axes[k]), 1.]])
        locked.append((k, length, route, snap.query("read", route),
                       query(index, route, [462, i, j])))
    check(snap.digest() == digest, "candidate wrote memory")
    for j, (k, length, route, dec, (picked, mask, stale)) in enumerate(locked):
        truth = independent_truth(world, k, length, cfg[-1])
        case = i*6+j
        all_gaps, close = supervision(d, poses, route)
        check(truth == "PENETRATION" or close >= -EPS, "spurious witness")
        r = dict(case=case, truth=truth, decision=dec["decision"], reason=dec["reason"],
                 depth=last(counts[:, k, 0]), rgb_last=last(counts[:, k, 1]),
                 pixels=int(counts[:, k, 1].sum()), depth_px=int(counts[:, k, 0].sum()),
                 eligible=int(mask.sum()), delayed=int(stale), snapshot=digest)
        for key, addr in picked.items():
            v = None if addr == -1 else verify(d, poses, route, addr)
            check(v is None or (mask[addr] and abs(v-all_gaps[addr]) < 1e-10), "readback")
            r[key], r[key+"_gap"] = addr, v
        ticks = list(count(route, points, frames))
        for key in ("raw", "accepted", "retained", "denied"):
            r[key] = last([v[key] for v in ticks])
        t = last([v["raw"]+v["old"] for v in ticks])
        r["loss"], r["lost"], r["rgb_at"], r["depth_at"] = "", -1, -1, -1
        if r["retained"] != 12 and t >= 0:
            r["loss"] = reason(ticks[t])
            r["lost"], r["rgb_at"], r["depth_at"] = t, counts[t, k, 1], counts[t, k, 0]
        if truth == "PENETRATION":
            losses.extend(dict(case=case, px_rgb=counts[u, k, 1], px_depth=counts[u, k, 0], **v)
                          for u, v in enumerate(ticks))
        rows.append(r)
        masks.append(mask)
        gaps.append(all_gaps)
    target = out/f"{i}.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, depth=d, pose=poses, axes=world.axes,
                            gaps=np.stack(gaps), mask=np.stack(masks), counts=counts)
    return i, rows, losses, sha(target)


def main(out, root):
    pins()
    check(sha(root/"done.json") == PREP and (root/"exit").read_text().strip() == "0", "input")
    rec = json.loads((root/"done.json").read_bytes())
    check(rec["direction"] == "reverse", "wrong arm")
    key = {i: k for k, group in rec["entries"].items() for i in group}
    old = read(C/"environment.csv")
    jobs = [(out, root, i, cfg, rec["files"][str(i)], rec["depth"][str(i)], key[i])
            for i, cfg in enumerate(schedule())]
    results, traces, pins_out = [], [], {}
    with get_context("spawn").Pool(4) as pool:
        for i, rows, losses, pin in pool.imap(run, jobs):
            for r in rows:
                orig = old[r["case"]]
                check(orig["truth"] == r["truth"] and
                      (orig["view"] != "missing" or orig["decision"] == r["decision"]), "truth")
            results.extend(rows)
            traces.extend(losses)
            pins_out[str(i)] = pin
            if (i+1) % 98 == 0:
                print("verified", i+1, flush=True)
    check(len(results) == 10584 and len(traces) == 4536*13, "coverage")
    write(out/"physical.csv", results)
    write(out/"ticks.csv", traces)
    store(out/"done.json", dict(parent=PREP, files=pins_out, physical=sha(out/"physical.csv"),
                                ticks=sha(out/"ticks.csv")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
