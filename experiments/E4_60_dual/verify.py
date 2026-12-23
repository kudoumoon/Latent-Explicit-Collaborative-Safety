"""Verify alternate sources from real archived observations. CPU, no held refitting."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_08_retrieval.index import column_index, MISSING
from experiments.E4_53_segment.scene import centers, make_layout, POST
from experiments.E4_59_recheck.physical import K, RAYS, EPS, tile, block, verify
from experiments.E4_52_history_binding.protocol import check, sha, store
from wms.spatial import distances, Body
from .train import ARMS, bind, choices, design, write

TRAIN = "2b995da21b79b9bf26bf1c2b13a2f6d3a459fde5c595fbb40b7c26511e19823d"
COLUMN = "cef502f907d39cad1c80fc864009c1ffeb37ca1dc4fe4afcc06303740c6f0204"
ALT = ARMS+("V", "C", "VL", "VJ", "VW", "VX")


def validate(run, rows, x):
    check(sha(run/"done.json") == TRAIN and (run/"exit").read_text().strip() == "0", "fits")
    for file, pin in json.loads((run/"done.json").read_text())["files"].items():
        check(sha(run/file) == pin, file)
    params = torch.load(run/"weights.pt", map_location="cpu", weights_only=True)
    with (run/"selection.csv").open() as f:
        predictions = list(csv.DictReader(f))
    for r, p in zip(rows, predictions, strict=True):
        check(all(str(v) == p[k] for k, v in r.items()), "selection key")
    folds = np.array([r["fold"] for r in rows])
    errors = []
    with np.load(run/"logits.npz", allow_pickle=False) as archive:
        for name in ARMS:
            scores = archive[name]
            data = design(x, name)
            for fold in range(6):
                par = params[name+str(fold)]
                check(np.array_equal(par["train"].numpy(), np.flatnonzero(folds != fold)), "fold")
                ix = np.flatnonzero(folds == fold)
                w = {k: v.numpy() for k, v in par["model"].items()}
                z = (data[ix]-par["mu"].numpy())/par["scale"].numpy()
                h = z @ w["0.weight"].T + w["0.bias"]
                rebuilt = (h*expit(h) @ w["2.weight"].T + w["2.bias"])[..., 0]
                errors.append(float(np.max(np.abs(rebuilt-scores[ix]))))
            top, alt = choices(scores, x["direct"])
            for j, r in enumerate(rows):
                for field, val in [("_tile", int(top[j])), ("_alt", int(alt[j])),
                                   ("_z", float(scores[j, top[j]]))]:
                    check(str(val) == predictions[j][name+field], "argmax mismatch")
                    r[name+field] = val
    check(len(errors) == 30 and np.isfinite(errors).all() and max(errors) < 1e-9, "parameter replay")
    return max(errors)


def surfaces(g, banned):
    allowed = (g[:, 1] > 0) & (np.arange(300)//100 != banned)
    if not allowed.any():
        return -1, None
    best = int(np.argmin(np.where(allowed, g[:, 2], np.inf)))
    return best, float(g[best, 2])


def columns(depth, poses):
    # Original backproject interface requires an RGB field. Only XYZ and row IDs
    # enter the index. Column selection does not access colors or truth.
    coords = np.empty((60, 80, 0), dtype=np.uint8)
    index = np.stack([column_index(dict(depth=d, camera_to_world=p, K=K,
                                       valid=np.ones_like(d, bool), rgb=coords))
                      for d, p in zip(depth[1:], poses[1:], strict=True)])
    t, u, j = np.where(index["row"] != MISSING)
    points = index[t, u, j]
    ids = tile(t+1, points["row"].astype(int)*80+u)
    return points["point"], ids, index.nbytes


def column_choice(col, path, banned):
    points, ids, _ = col
    keep = ids//100 != banned
    if not keep.any():
        return -1, None
    gaps = distances(points[keep], path, Body.half)-Body.radius
    i = int(gaps.argmin())
    return int(ids[keep][i]), float(gaps[i])


def protocol(row, geo, col):
    v, gap = geo
    row.update(V_alt=v, V_stored=gap, C_alt=col[0], C_stored=col[1])
    for m in "LJWX":
        row["V"+m+"_alt"] = v if gap is not None and gap < -EPS else row[m+"_alt"]
    for m in ALT:
        idx = row[m+"_alt"]
        check((idx == -1 and m in ("V", "C")) or
              (0 <= idx < 300 and idx//100 != row["direct"]//100), "excluded slot")


def witness(depth, poses, path, idx):
    t, y, x = block(idx)
    rays = RAYS[y, x].reshape(48, 3)
    p = (depth[t, y, x].reshape(4, 48, 1)*rays) @ poses[t, :3, :3].transpose(0, 2, 1)
    p += poses[t, None, :3, 3]
    p = p.reshape(-1, 3)
    gap = distances(p, path, Body.half)-Body.radius
    n = int(gap.argmin())
    frame = t.start+n//48
    pixel = (y.start+n%48//8)*80+x.start+n%8
    check(tile(frame, pixel) == idx, "pixel to tile")
    return frame, pixel, p[n], float(gap[n])


def angle(center, a, b):
    u, v = a[:2]-center, b[:2]-center
    return float(np.degrees(np.arctan2(abs(u[0]*v[1]-v[0]*u[1]), u @ v)))


def compare(row, src, depth, poses, path, cache):
    # Only called after choices are fixed. The private cylinder centres are
    # used solely to label the physical relationship for reporting.
    c = centers(make_layout(row["layout"]), row["state"])
    def owner(point):
        err = abs(np.linalg.norm(c-point[:2], axis=1)-POST)
        check((err < 1e-8).sum() == 1, "unassigned penetrating point")
        return int(err.argmin())
    def point(idx):
        t, px, p, g = witness(depth, poses, path, idx)
        check(abs(g-cache[idx]) < 1e-10 and g < -EPS, "geometry alignment")
        return t, px, p, owner(p)
    v = row["direct"]
    t, pixel, p, obj = point(v)
    check(tile(src["tick"], src["pixel"]) == v, "V3 source identity")
    raw = np.asarray(src["xyz"])
    sy, sx = divmod(src["pixel"], 80)
    st = src["tick"]
    world = poses[st, :3, :3] @ (RAYS[sy, sx]*depth[st, sy, sx])+poses[st, :3, 3]
    check(np.linalg.norm(raw-world) < 1.e-10, "original measured point")
    row.update(stored_tick=st, stored_pixel=src["pixel"], stored_obj=owner(raw),
               ref_tick=t, ref_pixel=pixel, ref_obj=obj)
    for m in ("J", "L", "VL"):
        idx = row[m+("_tile" if m != "VL" else "_alt")]
        if cache[idx] >= -EPS:
            continue
        k, px, q, label = point(idx)
        u, a, b = poses[st, :3, 3], poses[t, :3, 3], poses[k, :3, 3]
        row.update({m+"_tick": k, m+"_pixel": px, m+"_obj": label,
                    m+"_base": np.linalg.norm(a-b), m+"_dist": np.linalg.norm(p-q),
                    m+"_deg": angle(c[obj], a, b) if obj == label else None,
                    m+"_stored_deg": angle(c[label], u, b) if label == row["stored_obj"] else None})


def main(out, base, first, run):
    check(sha(Path("E4 v1/experiments/E4_08_retrieval/index.py")) == COLUMN, "column version")
    index, rows, x = bind(base, first)
    error = validate(run, rows, x)
    print("reconstructed", error, flush=True)
    cost = []
    for i, item in enumerate(index):
        folder = base/item["uid"]
        with np.load(folder/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        start = time.monotonic()
        col = columns(depth, poses)
        cost.append(dict(uid=item["uid"], column_bytes=col[2], seconds=time.monotonic()-start))
        for j, path in enumerate(paths):
            r = rows[6*i+j]
            slot = r["direct"]//100
            protocol(r, surfaces(x["g"][6*i+j], slot), column_choice(col, path, slot))
        if (i+1) % 54 == 0:
            print("indexed", i+1, flush=True)
    write(out/"locked.csv", rows)
    write(out/"index_cost.csv", cost)
    for i, item in enumerate(index):
        folder = base/item["uid"]
        with np.load(folder/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        with np.load(folder/"supervision.npz", allow_pickle=False) as f:
            gaps = f["gaps"]
        queries = json.loads((folder/"trace.json").read_text())["query"]
        for j, path in enumerate(paths):
            r = rows[6*i+j]
            slot = r["direct"]//100
            r["best_alt"] = gaps[j, np.arange(300)//100 != slot].min()
            cache = {}
            for name in ["direct"]+[m+"_tile" for m in ARMS]+[m+"_alt" for m in ALT]:
                idx = r[name]
                if idx != -1 and idx not in cache:
                    cache[idx] = verify(depth, poses, path, idx)
                    check(abs(cache[idx]-gaps[j, idx]) < 1e-10, "held point mismatch")
                r[name+"_gap"] = cache.get(idx)
            for m in "VC":
                if r[m+"_stored"] is not None:
                    check(r[m+"_alt_gap"] <= r[m+"_stored"]+1e-10, "lost stored witness")
            if r["onset"]:
                compare(r, queries[j]["source"], depth, poses, path, cache)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write(out/"cases.csv", [{k: r.get(k) for k in keys} for r in rows])
    store(out/"done.json", dict(train=TRAIN, discrepancy=error, files={n: sha(out/n)
                                for n in ("locked.csv", "cases.csv", "index_cost.csv")}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
