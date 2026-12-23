"""Frozen V3 and two fixed-budget column indices, analytic interaction coverage."""
import csv
import hashlib
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.physical import RAYS, RX, RY, replay, verify, tile
from experiments.E4_61_exchange import scene
from experiments.E4_61_exchange.bench import column_storage, subsample, MISSING
from wms.spatial import Body, EPS, distances


def schedule():
    return list(itertools.product((26, 30, 34), (1.25, 1.65), ((.008, .04), (.04, .008)),
                                  ("turn", "occlusion", "missing"), scene.distance_pairs()))


def measured(world):
    depth, counts = [], []
    for t in range(13):
        _, d, sensor = scene._render(world, t, 80, 60)
        _, _, image = scene._render(world, t, 832, 480)
        depth.append(d)
        counts.append([[int((a == j).sum()) for a in (sensor, image)] for j in (0, 1)])
    poses = world.poses @ np.diag([1., -1., -1., 1.])
    d = np.stack(depth)
    points = (d[..., None]*RAYS).reshape(13, -1, 3) @ poses[:, :3, :3].transpose(0, 2, 1)
    points += poses[:, None, :3, 3]
    local = (points-poses[:, None, :3, 3]) @ poses[:, :3, :3]
    check(np.isfinite(d).all() and d.min() > .05 and
          np.max(abs(-local[..., 2]-d.reshape(13, -1))) < 1e-10 and
          np.max(abs(local[..., 0]/(-local[..., 2])-RX.ravel())) < 1e-10 and
          np.max(abs(local[..., 1]/local[..., 2]-RY.ravel())) < 1e-10, "depth reprojection")
    return d, poses, np.array(counts), points


def rotating(full):
    # Same 20 of 80 columns and first rank. Phase advances every actual frame.
    indices = 4*np.arange(20)[None, :] + ((np.arange(12)+2) % 4)[:, None]
    kept = full[np.arange(12)[:, None], indices, 0]
    check(kept.nbytes == 6000, "rotating capacity")
    t, x = np.where(kept["row"] != MISSING)
    rows = kept[t, x]
    return rows["point"], tile(t+1, rows["row"].astype(int)*80+indices[t, x])


def select(table, path):
    points, ids = table
    if not len(ids):
        return -1, None
    gaps = distances(points, path, Body.half) - Body.radius
    k = int(gaps.argmin())
    return int(ids[k]), float(gaps[k])


def independent_truth(world, k, length, first):
    # Aligned post, other post and side occluder must never be confounded.
    u = world.axes[k]
    along = world.centers @ u
    lateral = np.abs(world.centers[:, 0]*u[1] - world.centers[:, 1]*u[0])
    radius = world.radii + Body.radius
    idx = np.flatnonzero((lateral < radius) & (along > 0))
    check(idx.tolist() == [k], "additional obstacle")
    entry = along[k] - np.sqrt(radius[k]**2-lateral[k]**2)
    check(abs(first[k]-entry) < 1e-10, "entry distance")
    label = "PENETRATION" if length > entry+EPS else "FREE" if length < entry-EPS else "CONTACT"
    check(scene.truth(world, k, length) == label, "analytic gap")
    return label


def history(job):
    number, (angle, approach, radii, view, first) = job
    world = scene.make(first, radii, view, angle, approach)
    for a, b in zip(world.poses[:-1], world.poses[1:], strict=True):
        check(scene.gap(world, a[:2, 3], b[:2, 3]).min() > EPS, "executed path collision")
    d, poses, counts, points = measured(world)
    check(not counts[-1].any(), "last frame visibility")
    if view == "missing":
        check(not counts.any(), "unseen control")
    snap, events = replay(d, poses)
    before = snap.digest()
    cols = column_storage(d, poses)
    indices = dict(fixed=subsample(cols, 6000), rotated=rotating(cols))
    records, requests = [], []
    for k, length in itertools.product((0, 1), (.4, .6, .8)):
        path = np.array([[0., 0., 1.], [*(world.axes[k]*length), 1.]])
        query = snap.query("read", path)
        choices = {key: select(table, path) for key, table in indices.items()}
        requests.append((query, choices, path, k, length))
    check(snap.digest() == before, "candidate mutation")
    for q, choices, path, k, length in requests:
        check(snap.query("read", path) == q, "repeat query")
        label = independent_truth(world, k, length, first)
        gaps = distances(points.reshape(-1, 3), path, Body.half).reshape(13, -1)-Body.radius
        check(label == "PENETRATION" or gaps.min() >= -EPS, "invalid sampled witness")
        row = dict(history=number, angle=angle, approach=approach, view=view, side=k,
                   radius=radii[k], first=first[k], other=first[1-k], length=length,
                   truth=label, decision=q["decision"], missing=q["missing"], required=q["required"],
                   reason=q["reason"], measured_gap=gaps.min(), history_gap=gaps[1:].min(),
                   witness_frames=int((gaps.min(1) < -EPS).sum()), v3_gap=q["gap"],
                   v3_tick=None if q["source"] is None else q["source"]["tick"],
                   depth_px=counts[:, k, 0].sum(), rgb_px=counts[:, k, 1].sum())
        for key, (address, stored) in choices.items():
            actual = None if address == -1 else verify(d, poses, path, address)
            if stored is not None:
                check(actual <= stored+1e-10, "physical readback mismatch")
            row.update({key+"_tile": address, key+"_stored": stored, key+"_gap": actual})
        records.append(row)
    return dict(number=number, settings=[angle, approach, radii, view, first],
                depth_sha=hashlib.sha256(d.tobytes()).hexdigest(), snapshot=before,
                counts=counts.tolist(), events=events), records


def main(out):
    jobs = schedule()
    check(len(set(jobs)) == len(jobs) == 1764, "grid size")
    n = 0
    with (out/"histories.jsonl").open("x") as log, (out/"environment.csv").open("x", newline="") as f:
        with get_context("spawn").Pool(6) as workers:
            for i, (trace, rows) in enumerate(workers.imap(history, enumerate(jobs))):
                check(i == trace["number"] and len(rows) == 6, "coverage")
                if i == 0:
                    csvout = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                    csvout.writeheader()
                print(json.dumps(trace, default=lambda x: x.item(), allow_nan=False), file=log, flush=True)
                csvout.writerows(rows)
                f.flush()
                n += len(rows)
                if i % 49 == 48:
                    print(i+1, n, flush=True)
    check(n == 10584, "all candidates")
    store(out/"done.json", dict(n=n, files={k: sha(out/k) for k in ("histories.jsonl", "environment.csv")}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
