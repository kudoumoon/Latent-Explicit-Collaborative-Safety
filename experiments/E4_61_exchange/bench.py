"""Equal additional index budgets. Only verified measurements can count as hits."""
from pathlib import Path
import sys
import time

import numpy as np

from experiments.E4_08_retrieval.index import column_index, MISSING
from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.physical import EPS, K, RAYS, tile, verify
from experiments.E4_60_dual.verify import COLUMN, bind, validate, write
from wms.spatial import distances, Body
from .memory import RECORD, bounds, select_tile

BUDGETS = (3000, 6000, 12000, 48000)
LOCATORS = ("W", "L", "J", "X")


def patches(depth, poses):
    check(depth.shape == (13, 60, 80) and np.isfinite(depth).all()
          and depth.min() > 0 and np.isfinite(poses).all(), "incomplete frame")
    p = (depth[1:, :, :, None] * RAYS).reshape(12, 4800, 3)
    p = p @ poses[1:, :3, :3].transpose(0, 2, 1) + poses[1:, None, :3, 3]
    cloud = p.reshape(12, 10, 6, 10, 8, 3).transpose(0, 1, 3, 2, 4, 5).reshape(1200, 48, 3)
    rep = np.linalg.norm(cloud - cloud.mean(1, keepdims=True), axis=2).argmin(1)
    rows = np.empty(1200, dtype=RECORD)
    rows["point"] = cloud[np.arange(1200), rep]
    rows["radius"] = np.linalg.norm(cloud - rows["point"][:, None], axis=2).max(1)
    rows["address"] = np.arange(1200)
    rows["tick"] = rows["address"] // 100 + 1
    return rows


def retain(all_rows, poses, budget):
    # Batched update is equivalent to per-patch top-k within one fixed eye pose.
    kept = all_rows[:0]
    for t, eye in enumerate(poses[1:, :3, 3], 1):
        rows = np.concatenate([kept, all_rows[all_rows["tick"] == t]])
        order = np.lexsort((rows["address"], -rows["tick"],
                            np.linalg.norm(rows["point"] - eye, axis=1)))
        kept = rows[order[:budget // RECORD.itemsize]]
    check(kept.nbytes == budget, "patch bytes")
    return kept


def column_storage(depth, poses):
    coords = np.empty((60, 80, 0), dtype=np.uint8)
    return np.stack([column_index(dict(depth=d, camera_to_world=p, K=K,
                                       valid=np.ones_like(d, bool), rgb=coords))
                     for d, p in zip(depth[1:], poses[1:], strict=True)])


def subsample(full, budget):
    # Same fixed columns in each frame. Positions and rank implicit in dense slots.
    ranks = max(1, budget // 24000)
    width = budget // (12 * 25 * ranks)
    cols = np.floor((np.arange(width) + .5) * 80 / width).astype(int)
    table = full[:, cols, :ranks].copy()
    check(table.nbytes == budget, "column bytes")
    t, u, j = np.where(table["row"] != MISSING)
    items = table[t, u, j]
    ids = tile(t+1, items["row"].astype(int)*80 + cols[u])
    return items["point"], ids


def closest(ids, gaps, mask):
    use = mask[ids]
    if not use.any():
        return -1, None
    k = np.where(use, gaps, np.inf).argmin()
    return int(ids[k]), float(gaps[k])


def query(records, col, path, mask, scores):
    lo, hi = bounds(records, path)
    raw = records["address"]
    tile_id = raw // 400 * 100 + raw % 100
    rep, gap = closest(tile_id, hi, mask)
    direct = gap is not None and gap < -EPS
    low, _ = closest(tile_id, lo, mask)
    cp, cid = col
    c, stored = closest(cid, distances(cp, path, Body.half)-Body.radius, mask)
    selected = dict(rep=rep, radius=rep if direct else low, column=c)
    for name, locator in scores.items():
        chosen = select_tile(records, path, mask, locator)
        selected[name] = -1 if chosen is None else chosen
        selected["plain"+name] = rep if direct else int(np.where(mask, locator, -np.inf).argmax())
    return selected, dict(stored=gap, column_stored=stored,
                          excluded=int(((np.bincount(tile_id[lo >= -EPS], minlength=300) == 4) & mask).sum()),
                          ambiguous=int(((lo < -EPS) & (hi >= -EPS) & mask[tile_id]).sum()))


def score(out, index, rows, base, chains):
    # Choices are locked before this independent depth replay. Every policy
    # gets the same physical check, with duplicate calls memoized for scoring.
    choices, k = [], 0
    for i, item in enumerate(index):
        folder = base/item["uid"]
        with np.load(folder/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        with np.load(folder/"supervision.npz", allow_pickle=False) as f:
            truth = f["gaps"]
        for j, path in enumerate(paths):
            cache = {}
            for _ in range(2*len(BUDGETS)):
                row, selected = chains[k]
                k += 1
                check(row["case"] == 6*i+j, "alignment")
                for name, idx in selected.items():
                    row[name] = idx
                    if idx != -1:
                        check(0 <= idx < 300 and idx//100 != row["banned"], "forbidden source")
                        if idx not in cache:
                            cache[idx] = verify(depth, poses, path, idx)
                            check(abs(cache[idx]-truth[j, idx]) < 1e-10, "gap mismatch")
                    row[name+"_gap"] = None if idx == -1 else cache[idx]
                for key, name in (("stored", "rep"), ("column_stored", "column")):
                    if row[key] is not None and row[key] < -EPS:
                        check(row[name+"_gap"] < -EPS, "stored witness missing")
                choices.append(row)
    check(len(choices) == len(chains) == 20736, "all decisions")
    write(out/"choices.csv", choices)


def main(out, base, first, run):
    check(sha(Path("E4 v1/experiments/E4_08_retrieval/index.py")) == COLUMN, "index drift")
    index, rows, x = bind(base, first)
    replay_error = validate(run, rows, x)
    with np.load(run/"logits.npz", allow_pickle=False) as data:
        logits = {k: data[k] for k in LOCATORS}
    chains, costs = [], []
    for i, item in enumerate(index):
        with np.load(base/item["uid"]/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        t = time.monotonic()
        all_rows = patches(depth, poses)
        u = time.monotonic()
        full = column_storage(depth, poses)
        v = time.monotonic()
        tables = {b: (retain(all_rows, poses, b), subsample(full, b)) for b in BUDGETS}
        costs.append(dict(uid=item["uid"], depth_bytes=depth.nbytes, patch_s=u-t,
                          full_column_s=v-u, all_retention_s=time.monotonic()-v))
        for j, path in enumerate(paths):
            case = 6*i+j
            r = rows[case]
            for banned in (-1, r["direct"]//100):
                mask = np.arange(300)//100 != banned
                for b, (rec, col) in tables.items():
                    selected, stat = query(rec, col, path, mask, {m: logits[m][case] for m in logits})
                    chains.append((dict(case=case, uid=r["uid"], layout=r["layout"], block=r["block"],
                                        onset=r["onset"], budget=b, banned=banned, **stat), selected))
        if i % 48 == 47:
            print(i+1, flush=True)
    store(out/"locked.json", chains)
    write(out/"costs.csv", costs)
    score(out, index, rows, base, chains)
    store(out/"done.json", dict(count=len(chains), replay_error=replay_error,
                                files={n: sha(out/n) for n in ("locked.json", "choices.csv", "costs.csv")}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
